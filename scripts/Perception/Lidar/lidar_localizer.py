"""robot-core's LiDAR localization (lidar_bridge) for one robot in the sim,
off the physics thread.

robot-core's pipeline can take hundreds of ms on some frames (see the
TODO(robot-core) in native/tools/lidar_bridge.cpp), so a worker thread owns
the bridge and does every call on it, in order. The physics thread only
queues work (pose, scans, reset) and reads the latest results (snapshot()).
ctypes releases the GIL during the DLL calls, so physics keeps running.

If the worker falls behind, it still gives every sweep to the pipeline but
only runs a frame on the newest ones, skipping the frames in between
(SKIPPED in the outcomes), like the Nano's registration thread would, so the
lag can't build up.

The EKF's pose is field_frame.TruthPose: the true pose plus Gaussian noise.

With config.LIDAR_LOG, the worker logs every sweep and frame (lidar_log.py).
"""

import bisect
import math
import queue
import threading
import time
from collections import Counter, deque

import carb

import drivetrain_config as config
import field_frame
import lidar_bridge
import lidar_log
from lidar_log import pose_dict

# truth kept for comparing published poses with, s
TRUTH_HISTORY = 2.0


def _angle_diff(a, b):
    return math.atan2(math.sin(a - b), math.cos(a - b))


class LidarLocalizer:
    """Queue poses and scans in; read snapshot() for the results."""

    def __init__(self):
        # raises if the DLL or the static map can't be loaded
        self.bridge = lidar_bridge.LidarBridge()
        self.map_points = self.bridge.map_points
        self.log = None
        if config.LIDAR_LOG:
            self.log = lidar_log.LidarLog(
                config.LIDAR_LOG_FILE, self.map_points,
                lidar_bridge.JETSON_NANO_DIR,
            )
        self._frames_since_stats = 0
        self.noisy = field_frame.TruthPose()
        self.queue = queue.Queue()
        self.lock = threading.Lock()
        self.last_t = None
        # worker-side state
        # (t_us, exact field pose, noisy pose the EKF got), each (x, y, theta)
        self._truth = deque()
        # shared results, guarded by lock
        self._outcomes = Counter()
        self._errors = []  # (position in, heading deg) of published poses
        self._step_ms = []
        self._measurement = None  # (x, y, theta) of the last published pose
        self._main = None
        self._backlog = 0
        self.thread = threading.Thread(
            target=self._run, name="LidarLocalizer", daemon=True
        )
        self.thread.start()

    # physics thread

    def update(self, t, world_pose, scans):
        """One physics step at sim time t (s): the robot's true world pose
        (x m, y m, Isaac yaw rad) and the sweeps lidar_sensor finished."""
        if self.last_t is not None and t < self.last_t:
            # the timeline restarted: robot-core's clocks only go forward
            self.queue.put(("restart",))
        self.last_t = t
        t_us = round(t * 1e6)
        truth = field_frame.field_from_world(*world_pose)
        self.queue.put(("pose", t_us, truth, self.noisy(*world_pose)))
        if scans:
            self.queue.put(("scans", t_us, scans))

    def reset(self, t, world_pose):
        """The robot was moved (auton start): main_ekf_ jumps to its true
        pose."""
        self.queue.put(
            ("reset", round(t * 1e6), field_frame.field_from_world(*world_pose))
        )

    def snapshot(self, clear=False):
        """Results since the last clear: outcome counts, published pose errors
        [(in, deg)], step times (ms), the last published pose and main_ekf_'s
        pose (field frame, or None), and how many steps' sweeps wait in the
        queue (backlog)."""
        with self.lock:
            result = {
                "outcomes": Counter(self._outcomes),
                "errors": list(self._errors),
                "step_ms": list(self._step_ms),
                "measurement": self._measurement,
                "main": self._main,
                "backlog": self._queued_scans(),
            }
            if clear:
                self._outcomes.clear()
                self._errors.clear()
                self._step_ms.clear()
        return result

    def close(self):
        self.queue.put(("close",))
        self.thread.join(timeout=5.0)
        if not self.thread.is_alive():
            self.bridge.close()
            if self.log is not None:
                self.log.close()

    # worker thread

    def _run(self):
        while True:
            item = self.queue.get()
            try:
                if item[0] == "close":
                    self._log_stats()
                    return
                self._handle(item)
            except Exception as error:
                carb.log_error(f"LiDAR localization: {error}")

    def _handle(self, item):
        kind = item[0]
        if kind == "pose":
            _, t_us, truth, noisy = item
            self.bridge.pose(t_us, *noisy)
            self._truth.append((t_us, truth, noisy))
            if self.log is not None and config.LIDAR_LOG_POSE_STEPS:
                self.log.write({
                    "type": "pose", "t": t_us / 1e6,
                    "truth": pose_dict(truth), "ekf_input": pose_dict(noisy),
                })
            while self._truth[-1][0] - self._truth[0][0] > TRUTH_HISTORY * 1e6:
                self._truth.popleft()
        elif kind == "reset":
            _, t_us, pose = item
            self.bridge.reset(t_us, *pose)
            if self.log is not None:
                self.log.write({"type": "reset", "t": t_us / 1e6,
                                "pose": pose_dict(pose)})
            with self.lock:
                self._measurement = None
        elif kind == "restart":
            self.bridge.close()
            self._log_stats()
            self.bridge = lidar_bridge.LidarBridge()
            self._truth.clear()
            if self.log is not None:
                self.log.write({"type": "restart"})
            with self.lock:
                self._measurement = None
                self._main = None
        elif kind == "scans":
            _, t_us, scans = item
            for scan in scans:
                kept = self.bridge.add_scan(scan)
                if self.log is not None:
                    self._log_scan(t_us, scan, kept)
            if self._scans_waiting():
                # behind: newer sweeps are queued, so run the frame on those
                with self.lock:
                    self._outcomes["SKIPPED"] += 1
                if self.log is not None:
                    self.log.write({"type": "frame", "t": t_us / 1e6,
                                    "outcome": "SKIPPED",
                                    "backlog": self.queue.qsize()})
                return
            start = time.perf_counter()
            outcome = self.bridge.step(t_us)
            step_ms = (time.perf_counter() - start) * 1000.0
            name = (lidar_bridge.OUTCOMES[outcome] if outcome >= 0
                    else "ERROR")
            measurement = None
            error = None
            m = None
            if outcome == lidar_bridge.PUBLISHED:
                m = self.bridge.measurement()
                measurement = (m.x, m.y, m.theta)
                at_ref = self._truth_at(m.t_us)
                if at_ref is not None:
                    truth = at_ref[0]
                    error = (
                        math.hypot(m.x - truth[0], m.y - truth[1]),
                        abs(math.degrees(_angle_diff(m.theta, truth[2]))),
                    )
            main = self.bridge.main_pose()
            with self.lock:
                self._outcomes[name] += 1
                if outcome != lidar_bridge.NO_CLOUD:
                    self._step_ms.append(step_ms)
                if measurement is not None:
                    self._measurement = measurement
                if error is not None:
                    self._errors.append(error)
                self._main = main
            # after the results, so a logging problem can't hold them back
            if self.log is not None and outcome != lidar_bridge.NO_CLOUD:
                self._log_frame(t_us, name, step_ms, m, main)

    def _queued_scans(self):
        """How many steps' sweeps wait in the queue."""
        with self.queue.mutex:
            return sum(1 for item in self.queue.queue if item[0] == "scans")

    def _scans_waiting(self):
        """True if another step's sweeps are already queued."""
        return self._queued_scans() > 0

    def _log_scan(self, t_us, scan, kept):
        ranges = [p.range_in for p in scan.points]
        record = {
            "type": "scan", "t": t_us / 1e6, "sensor": scan.sensor_id,
            "t_start_us": scan.t_start_us, "t_end_us": scan.t_end_us,
            "points": len(ranges),
            # after robot-core's self-filter (range limits, footprint,
            # blocked bearings); -1 if it refused the scan
            "kept": kept,
            "range_min": min(ranges) if ranges else None,
            "range_max": max(ranges) if ranges else None,
            "range_mean": sum(ranges) / len(ranges) if ranges else None,
        }
        if config.LIDAR_LOG_POINTS:
            # [range in, bearing rad, stamp us, quality] per point
            record["returns"] = [
                [p.range_in, p.bearing_rad, p.stamp_us, p.quality]
                for p in scan.points
            ]
        self.log.write(record)

    def _log_frame(self, t_us, outcome, step_ms, m, main):
        """One pipeline frame (not NO_CLOUD frames: those only wait for the
        other sensor's sweep)."""
        guess = self.bridge.guess()
        odom = self.bridge.odom()
        voxels, points = self.bridge.local_map()
        diag = self.bridge.last_frame()
        result = diag["result"]
        record = {
            "type": "frame", "t": t_us / 1e6, "outcome": outcome,
            "step_ms": step_ms, "backlog": self.queue.qsize(),
            # the main_ekf_ pose the initial guess came from: at the cloud's
            # reference time, or the latest as a fallback
            "guess": None if guess is None else {
                "t_us": guess[0], **pose_dict(guess[1:4]),
                "source": guess[4],
            },
            "measurement": None,
            "main_ekf_after": pose_dict(main),
            "odom_ekf": None if odom is None else {
                "t_us": odom[0], **pose_dict(odom[1:4])},
            "local_map": {"voxels": voxels, "points": points},
            # robot-core's FrameDiagnostics: the cloud, the threshold, ICP
            # and the heading check
            "cloud": {
                "points": diag["cloud_points"],
                "dropped": diag["dropped_points"],
                "single_sensor": diag["single_sensor"],
                "merge_points": diag["merge_points"],
                "icp_points": diag["icp_points"],
            },
            "icp": {
                "sigma_in": diag["sigma_in"],
                "tau_in": diag["tau_in"],
                "tracking": diag["tracking"],
                "warmup_frames_left": diag["warmup_frames_left"],
                "warming_up": diag["warming_up"],
                "wide_retry": diag["wide_retry"],
                "wide_retry_kept": diag["wide_retry_kept"],
                "pose": None if result is None else pose_dict(result["pose"]),
                "correspondences": None if result is None
                else result["correspondences"],
                "static_correspondences": None if result is None
                else result["static_correspondences"],
                "inlier_ratio": None if result is None
                else result["inlier_ratio"],
                "mean_residual_in": None if result is None
                else result["mean_residual"],
                "iterations": None if result is None else result["iterations"],
                "converged": None if result is None else result["converged"],
                "degenerate": None if result is None else result["degenerate"],
                # H = sum w J^T J about the robot's pose (x, y, theta)
                "hessian": None if result is None else result["hessian"],
                "static_share": diag["static_share"],
                "fit_score": diag["fit_score"],
                "icp_ms": diag["icp_us"] / 1000.0,
                "heading_check": diag["heading_check"],
                "heading_check_ms": diag["heading_check_us"] / 1000.0,
                "frame_ms": diag["total_us"] / 1000.0,
            },
        }
        ref_us = m.t_us if m is not None else (guess[0] if guess else None)
        at_ref = self._truth_at(ref_us) if ref_us is not None else None
        if at_ref is not None:
            truth, noisy = at_ref
            record["truth_at_ref"] = pose_dict(truth)
            record["ekf_input_at_ref"] = pose_dict(noisy)
            if guess is not None:
                record["guess_error"] = self._error(guess[1:4], truth)
        if m is not None:
            cov = m.cov
            record["measurement"] = {
                "t_us": m.t_us, **pose_dict((m.x, m.y, m.theta)),
                # x, y, theta order; in^2, in*rad, rad^2
                "cov": cov,
                "sigma_x": math.sqrt(max(cov[0][0], 0.0)),
                "sigma_y": math.sqrt(max(cov[1][1], 0.0)),
                "sigma_theta_deg": math.degrees(
                    math.sqrt(max(cov[2][2], 0.0))),
                "flags": m.flags,
                "latency_us": self.bridge.stats()["last_latency_us"],
            }
            if at_ref is not None:
                record["error"] = self._error((m.x, m.y, m.theta), at_ref[0])
            if guess is not None:
                # how far ICP moved the guess
                record["correction"] = self._error(
                    (m.x, m.y, m.theta), guess[1:4])
        self.log.write(record)
        self._frames_since_stats += 1
        if self._frames_since_stats >= config.LIDAR_LOG_STATS_FRAMES:
            self._log_stats()

    def _log_stats(self):
        if self.log is None:
            return
        self._frames_since_stats = 0
        stats = self.bridge.stats()
        self.log.write({
            "type": "stats",
            "t": None if self.last_t is None else self.last_t,
            "outcomes": {k: v for k, v in stats.items()
                         if k in lidar_bridge.OUTCOMES},
            **{k: v for k, v in stats.items()
               if k not in lidar_bridge.OUTCOMES},
        })

    @staticmethod
    def _error(pose, reference):
        """pose minus reference: dx, dy, distance (in), dtheta (deg)."""
        dx, dy = pose[0] - reference[0], pose[1] - reference[1]
        return {"dx": dx, "dy": dy, "distance": math.hypot(dx, dy),
                "dtheta_deg": math.degrees(_angle_diff(pose[2], reference[2]))}

    def _truth_at(self, t_us):
        """(exact field pose, noisy pose the EKF got) at t_us, from the
        nearest stored step, or None."""
        if not self._truth:
            return None
        times = [entry[0] for entry in self._truth]
        i = bisect.bisect_left(times, t_us)
        candidates = [j for j in (i - 1, i) if 0 <= j < len(times)]
        j = min(candidates, key=lambda k: abs(times[k] - t_us))
        if abs(times[j] - t_us) > 20000:
            return None
        return self._truth[j][1], self._truth[j][2]
