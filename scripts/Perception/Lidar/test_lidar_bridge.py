"""Check lidar_bridge.dll (robot-core's LiDAR localization) without Isaac Sim.

Ray-traces robot-core's own static map slice (at the LiDAR height) with the
sim's two LiDARs (config.LIDAR_MOUNTS: mounts, blocked bearings) while the
robot drives, builds C1-style sweeps with lidar_sensor.SweepAssembler, and
runs them through the bridge with field_frame.TruthPose as the EKF's pose.

1. Tracking: the EKF's pose is the truth plus noise; the published LiDAR
   poses should land on the truth.
2. Correction: the EKF is reset a few inches and degrees off the truth; the
   LiDAR should pull main_ekf_ back onto it.

usage (from the repo root, after scripts\\build_native.bat):
    python scripts/Perception/Lidar/test_lidar_bridge.py
"""

import math
import random
import sys
from collections import Counter

import numpy as np
import yaml

from pathlib import Path

# scripts/Motion (config, model) and scripts/Perception(/Lidar) on the path
_SCRIPTS = Path(__file__).resolve().parents[2]
for _folder in ("Motion", "Perception", "Perception/Lidar"):
    sys.path.insert(0, str(_SCRIPTS / _folder))

import drivetrain_config as config
import field_frame
import lidar_bridge
import lidar_sensor as lidar

DT = 1.0 / config.PHYSICS_STEPS_PER_SECOND
N = config.LIDAR_SAMPLES_PER_SWEEP


def map_segments(height_in):
    """The static map slice at height_in as an (n, 4) array of segments."""
    path = lidar_bridge.JETSON_NANO_DIR / "config" / "field_3d_2026_2027.yaml"
    data = yaml.safe_load(open(path))
    layer = next(s for s in data["slices"]
                 if s["z_min"] <= height_in < s["z_max"])
    segments = []
    for item in layer["walls"] + layer["elements"]:
        if item["type"] == "segment":
            segments.append((*item["from"], *item["to"]))
        elif item["type"] == "polygon":
            pts = item["points"]
            segments += [(*pts[i], *pts[(i + 1) % len(pts)])
                         for i in range(len(pts))]
    return np.array(segments, dtype=float)


def truth(t):
    """True field pose at t (s): (x in, y in, heading rad), driving a figure
    eight across the field's open middle-south, facing where it goes."""
    x = 25.0 * math.sin(0.4 * t)
    y = -48.0 + 8.0 * math.sin(0.8 * t)
    vx = 10.0 * math.cos(0.4 * t)
    vy = 6.4 * math.cos(0.8 * t)
    return x, y, math.atan2(vx, vy)


def ring_depths(segments, mount, pose):
    """Depth (m) of every ring sample against the map, inf for no hit."""
    x, y, h = pose
    # sensor position: robot x right, y forward
    sx = x + mount["x_in"] * math.cos(h) + mount["y_in"] * math.sin(h)
    sy = y - mount["x_in"] * math.sin(h) + mount["y_in"] * math.cos(h)
    angles = h + mount["psi_rad"] + 2.0 * np.pi * np.arange(N) / N
    dx, dy = np.sin(angles)[:, None], np.cos(angles)[:, None]
    ax, ay, bx, by = (segments[:, i][None, :] for i in range(4))
    ex, ey = bx - ax, by - ay
    denom = dx * ey - dy * ex
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((ax - sx) * ey - (ay - sy) * ex) / denom
        u = ((ax - sx) * dy - (ay - sy) * dx) / denom
    hit = (np.abs(denom) > 1e-12) & (t > 1e-6) & (u >= 0) & (u <= 1)
    t = np.where(hit, t, np.inf).min(axis=1)
    return t * config.INCH


def angle_diff(a, b):
    return math.atan2(math.sin(a - b), math.cos(a - b))


def run(duration, offset=None, label=""):
    """Drives for duration s. offset: (dx in, dy in, dtheta deg) to reset the
    EKF off the truth at the start. Returns (outcomes, errors, main errors)."""
    segments = map_segments(config.LIDAR_MOUNTS[0]["height_in"])
    bridge = lidar_bridge.LidarBridge()
    noisy = field_frame.TruthPose(seed=1)
    assemblers = [
        lidar.SweepAssembler(
            m["sensor_id"], N, config.LIDAR_SWEEP_PERIOD,
            phase=config.LIDAR_PHASES[i % len(config.LIDAR_PHASES)],
            noise_in=config.LIDAR_RANGE_NOISE, quality=config.LIDAR_QUALITY,
            rng=random.Random(i), mount=m,
        )
        for i, m in enumerate(config.LIDAR_MOUNTS)
    ]

    def feed(t):
        # the EKF follows the true pose plus noise, given as a world pose
        bridge.pose(round(t * 1e6), *noisy(*field_frame.world_from_field(*truth(t))))

    feed(0.0)
    if offset is not None:
        # main_ekf_ jumps off the truth; from here the mock moves it by the
        # motion it's given, so it stays off until the LiDAR corrects it
        x, y, h = truth(0.0)
        bridge.reset(0, x + offset[0], y + offset[1],
                     h + math.radians(offset[2]))
    outcomes = Counter()
    errors, main_errors = [], []
    steps = round(duration / DT)
    for step in range(1, steps + 1):
        t_prev, t = (step - 1) * DT, step * DT
        feed(t)
        pose = truth(t)
        finished = []
        for mount, assembler in zip(config.LIDAR_MOUNTS, assemblers):
            depths = ring_depths(segments, mount, pose)
            finished += assembler.add_step(t_prev, t, depths,
                                           config.LIDAR_MAX_RANGE)
        for scan in finished:
            if bridge.add_scan(scan) < 0:
                outcomes["add_scan failed"] += 1
        if finished:
            outcome = bridge.step(round(t * 1e6))
            name = (lidar_bridge.OUTCOMES[outcome] if outcome >= 0
                    else "ERROR")
            outcomes[name] += 1
            if outcome == lidar_bridge.PUBLISHED:
                m = bridge.measurement()
                tx, ty, th = truth(m.t_us / 1e6)
                errors.append((t, math.hypot(m.x - tx, m.y - ty),
                               abs(math.degrees(angle_diff(m.theta, th))),
                               m.flags))
        mx, my, mth = bridge.main_pose()
        tx, ty, th = pose
        main_errors.append((t, math.hypot(mx - tx, my - ty),
                            abs(math.degrees(angle_diff(mth, th)))))
    stats = bridge.stats()
    bridge.close()
    print(f"{label}: map {segments.shape[0]} segments; frames "
          + ", ".join(f"{k} {v}" for k, v in outcomes.most_common())
          + f"; max latency {stats['max_latency_us'] / 1000:.1f} ms")
    return outcomes, errors, main_errors


def main():
    failures = []
    m0 = config.LIDAR_MOUNTS[0]
    print(f"scan height {m0['height_in']} in, mounts "
          + ", ".join(f"({m['x_in']:g}, {m['y_in']:g})" for m in config.LIDAR_MOUNTS)
          + f", pose noise {config.LIDAR_POSE_NOISE_XY} in / "
            f"{config.LIDAR_POSE_NOISE_HEADING} deg, range noise "
            f"{config.LIDAR_RANGE_NOISE} in")

    outcomes, errors, _ = run(10.0, label="1. tracking")
    if not errors:
        failures.append("tracking: nothing published")
    else:
        pos = [e[1] for e in errors]
        head = [e[2] for e in errors]
        flags = Counter(f for e in errors for f in e[3])
        published = outcomes["PUBLISHED"] / max(
            sum(v for k, v in outcomes.items() if k != "NO_CLOUD"), 1)
        print(f"   {len(errors)} poses published ({published:.0%} of frames "
              f"with a cloud); position error mean {np.mean(pos):.2f} in, "
              f"max {max(pos):.2f} in; heading error mean {np.mean(head):.2f} "
              f"deg, max {max(head):.2f} deg; flags {dict(flags)}")
        if published < 0.8:
            failures.append(f"tracking: only {published:.0%} published")
        if np.mean(pos) > 0.5 or max(pos) > 1.5:
            failures.append("tracking: position error too large")
        if np.mean(head) > 0.5 or max(head) > 1.5:
            failures.append("tracking: heading error too large")

    offset = (4.0, -3.0, 3.0)
    _, errors, main_errors = run(
        6.0, offset=offset,
        label=f"2. correction from ({offset[0]:+g} in, {offset[1]:+g} in, "
              f"{offset[2]:+g} deg) off")
    start = main_errors[0]
    end = [e for e in main_errors if e[0] > 5.0]
    end_pos = np.mean([e[1] for e in end])
    end_head = np.mean([e[2] for e in end])
    print(f"   main_ekf_ off by {start[1]:.2f} in / {start[2]:.2f} deg at the "
          f"start, {end_pos:.2f} in / {end_head:.2f} deg over the last second; "
          f"{len(errors)} poses published")
    if end_pos > 1.0 or end_head > 1.0:
        failures.append("correction: main_ekf_ didn't come back to the truth")

    if failures:
        print("FAILED:")
        for failure in failures:
            print("  " + failure)
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
