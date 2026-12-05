"""A JSON Lines log of the sim's LiDARs, robot-core's LiDAR pipeline (ICP)
and its EKF, to pass along for tuning.

One JSON object per line, each with a "type":
  meta     first line: when, commits, the sim's LiDAR settings, robot-core's
           LIDAR_* and MOCK_EKF_* constants, the static map, units
  scan     a finished sweep from one sensor: size, points kept after
           robot-core's self-filter, range spread (and every point if
           config.LIDAR_LOG_POINTS)
  frame    one pipeline frame: outcome, how long it took, the initial guess,
           robot-core's FrameDiagnostics (cloud sizes, threshold sigma/tau, ICP
           correspondences, inliers, residual, iterations, Hessian, static
           share, fit score, heading check, timings),
           the published pose and covariance, ICP's correction, errors
           against the truth, main_ekf_ and odom_ekf_ after, the local map
  pose     every physics step's true pose and the noisy pose the EKF got
           (only if config.LIDAR_LOG_POSE_STEPS)
  reset    the EKF was reset to the robot's pose (auton start)
  restart  the timeline restarted, so the pipeline was rebuilt
  stats    robot-core's counters since start, every LIDAR_LOG_STATS_FRAMES
           frames and at the end

Poses are robot-core's field frame: x, y in inches, theta_deg clockwise from
+y. Times: t in s of sim time, *_us in us on the same clock.

Read it with e.g. pandas.read_json(path, lines=True).
"""

import json
import math
import subprocess
from datetime import datetime, timezone

import drivetrain_config as config


def _round(value, digits=4):
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, digits)
    if isinstance(value, (list, tuple)):
        return [_round(v, digits) for v in value]
    if isinstance(value, dict):
        return {k: _round(v, digits) for k, v in value.items()}
    return value


def pose_dict(pose):
    """(x in, y in, theta rad) as a log dict, or None."""
    if pose is None:
        return None
    return {"x": pose[0], "y": pose[1], "theta_deg": math.degrees(pose[2])}


def _commit(folder):
    try:
        return subprocess.run(
            ["git", "-C", str(folder), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip() or None
    except Exception:
        return None


class LidarLog:
    """Writes the log; every write after the meta line is from one thread."""

    def __init__(self, path, map_points, jetson_nano_dir):
        self.file = open(path, "w", encoding="utf-8", buffering=1)
        self.path = path
        robot_core = {
            k: v for k, v in config._robot.items()
            if k.startswith(("LIDAR_", "MOCK_EKF_"))
        }
        self.write({
            "type": "meta",
            "created": datetime.now(timezone.utc).isoformat(),
            "dreamsim_commit": _commit(config.REPO_ROOT),
            "robot_core_commit": _commit(jetson_nano_dir),
            "units": "poses in robot-core's field frame: x, y in, theta_deg "
                     "clockwise from +y; t in s, *_us in us (sim clock); "
                     "ranges in, bearings rad (sensor frame, clockwise)",
            "sim": {
                "physics_hz": config.PHYSICS_STEPS_PER_SECOND,
                "mounts": [
                    {**m, "blocked_deg": [[math.degrees(a), math.degrees(b)]
                                          for a, b in m.get("blocked", ())]}
                    for m in config.LIDAR_MOUNTS
                ],
                "sweep_period_s": config.LIDAR_SWEEP_PERIOD,
                "samples_per_sweep": config.LIDAR_SAMPLES_PER_SWEEP,
                "range_m": [config.LIDAR_MIN_RANGE, config.LIDAR_MAX_RANGE],
                "range_noise_in": config.LIDAR_RANGE_NOISE,
                "dropout": config.LIDAR_DROPOUT,
                "phases": config.LIDAR_PHASES,
                "quality": config.LIDAR_QUALITY,
                "seed": config.LIDAR_SEED,
                "pose_noise_xy_in": config.LIDAR_POSE_NOISE_XY,
                "pose_noise_heading_deg": config.LIDAR_POSE_NOISE_HEADING,
                "field_rotation_deg": config.FIELD_ROTATION_DEG,
                "ekf": "robot-core MockEkf, no drift, fed the noisy pose",
            },
            "robot_core_constants": robot_core,
            "static_map": {
                "scan_height_in": config.LIDAR_MOUNTS[0]["height_in"],
                "points": map_points,
            },
        })

    def write(self, record):
        self.file.write(json.dumps(_round(record), separators=(",", ":")))
        self.file.write("\n")

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None
