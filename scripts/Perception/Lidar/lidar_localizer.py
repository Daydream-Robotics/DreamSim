"""robot-core's LiDAR localization (lidar_bridge) for one robot in the sim,
off the physics thread.

robot-core's pipeline can take hundreds of ms on some frames (see the
TODO(robot-core) in native/tools/lidar_bridge.cpp), so a worker thread owns
the bridge and does every call on it, in order. The physics thread only
queues work (pose, scans, reset) and reads the latest results (snapshot()).
ctypes releases the GIL during the DLL calls, so physics keeps running.

The EKF's pose is field_frame.TruthPose: the true pose plus Gaussian noise.
"""

import bisect
import math
import queue
import threading
import time
from collections import Counter, deque

import carb

import field_frame
import lidar_bridge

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
        self.noisy = field_frame.TruthPose()
        self.queue = queue.Queue()
        self.lock = threading.Lock()
        self.last_t = None
        # worker-side state
        self._truth = deque()  # (t_us, (x, y, theta)) exact field poses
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
        pose (field frame, or None), and how many items wait in the queue."""
        with self.lock:
            result = {
                "outcomes": Counter(self._outcomes),
                "errors": list(self._errors),
                "step_ms": list(self._step_ms),
                "measurement": self._measurement,
                "main": self._main,
                "backlog": self.queue.qsize(),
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

    # worker thread

    def _run(self):
        while True:
            item = self.queue.get()
            try:
                if item[0] == "close":
                    return
                self._handle(item)
            except Exception as error:
                carb.log_error(f"LiDAR localization: {error}")

    def _handle(self, item):
        kind = item[0]
        if kind == "pose":
            _, t_us, truth, noisy = item
            self.bridge.pose(t_us, *noisy)
            self._truth.append((t_us, truth))
            while self._truth[-1][0] - self._truth[0][0] > TRUTH_HISTORY * 1e6:
                self._truth.popleft()
        elif kind == "reset":
            _, t_us, pose = item
            self.bridge.reset(t_us, *pose)
            with self.lock:
                self._measurement = None
        elif kind == "restart":
            self.bridge.close()
            self.bridge = lidar_bridge.LidarBridge()
            self._truth.clear()
            with self.lock:
                self._measurement = None
                self._main = None
        elif kind == "scans":
            _, t_us, scans = item
            for scan in scans:
                self.bridge.add_scan(scan)
            start = time.perf_counter()
            outcome = self.bridge.step(t_us)
            step_ms = (time.perf_counter() - start) * 1000.0
            name = (lidar_bridge.OUTCOMES[outcome] if outcome >= 0
                    else "ERROR")
            measurement = None
            error = None
            if outcome == lidar_bridge.PUBLISHED:
                m = self.bridge.measurement()
                measurement = (m.x, m.y, m.theta)
                truth = self._truth_at(m.t_us)
                if truth is not None:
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

    def _truth_at(self, t_us):
        """Exact field pose at t_us, from the nearest stored step."""
        if not self._truth:
            return None
        times = [t for t, _ in self._truth]
        i = bisect.bisect_left(times, t_us)
        candidates = [j for j in (i - 1, i) if 0 <= j < len(times)]
        j = min(candidates, key=lambda k: abs(times[k] - t_us))
        if abs(times[j] - t_us) > 20000:
            return None
        return self._truth[j][1]
