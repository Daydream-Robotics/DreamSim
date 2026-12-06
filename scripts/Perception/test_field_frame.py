"""Check field_frame.py without Isaac Sim.

usage (from the repo root): python scripts/Perception/test_field_frame.py
"""

import math
import random
import statistics
import sys

from pathlib import Path

# scripts/Motion (config, model) and scripts/Perception(/Lidar) on the path
_SCRIPTS = Path(__file__).resolve().parents[1]
for _folder in ("Motion", "Perception", "Perception/Lidar"):
    sys.path.insert(0, str(_SCRIPTS / _folder))

import drivetrain_config as config
import field_frame

failures = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        failures.append(name)


def close(a, b, tol=1e-9):
    return all(abs(p - q) < tol for p, q in zip(a, b))


def angle_close(a, b, tol=1e-9):
    return abs(math.atan2(math.sin(a - b), math.cos(a - b))) < tol


print(f"FIELD_ROTATION_DEG = {config.FIELD_ROTATION_DEG}")
if config.FIELD_ROTATION_DEG == 180.0:
    I = config.INCH
    # A red field part in the scene, at world (+23.8, +46.6) in: on robot-core's
    # red side (-x).
    x, y, _ = field_frame.field_from_world(23.8 * I, 46.6 * I, 0.0)
    check("scene red part lands at field -x", close((x, y), (-23.8, -46.6), 1e-6), f"({x:.1f}, {y:.1f})")
    # Facing world +x is facing field -x: heading -90 deg.
    _, _, h = field_frame.field_from_world(0.0, 0.0, 0.0)
    check("facing world +x is heading -90 deg", angle_close(h, -math.pi / 2), f"{math.degrees(h):.1f}")
    # Facing world +y is facing field -y: heading 180 deg.
    _, _, h = field_frame.field_from_world(0.0, 0.0, math.pi / 2)
    check("facing world +y is heading 180 deg", angle_close(h, math.pi), f"{math.degrees(h):.1f}")
    # Walls stay walls: world corner (+70.2, -70.2) in is field (-70.2, +70.2).
    x, y, _ = field_frame.field_from_world(70.2 * I, -70.2 * I, 0.0)
    check("corner maps to the opposite corner", close((x, y), (-70.2, 70.2), 1e-6), f"({x:.1f}, {y:.1f})")

# Round trips, any pose.
rng = random.Random(1)
worst = 0.0
for _ in range(1000):
    pose = (rng.uniform(-1.8, 1.8), rng.uniform(-1.8, 1.8), rng.uniform(-math.pi, math.pi))
    back = field_frame.world_from_field(*field_frame.field_from_world(*pose))
    err = max(abs(back[0] - pose[0]), abs(back[1] - pose[1]),
              abs(math.atan2(math.sin(back[2] - pose[2]), math.cos(back[2] - pose[2]))))
    worst = max(worst, err)
check("world -> field -> world round trip", worst < 1e-9, f"worst {worst:.1e}")

# Moving forward in the world is moving forward along the field heading
# (a rotation, not a mirror).
worst = 0.0
for _ in range(200):
    wx, wy, yaw = rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-math.pi, math.pi)
    a = field_frame.field_from_world(wx, wy, yaw)
    b = field_frame.field_from_world(wx + 0.01 * math.cos(yaw), wy + 0.01 * math.sin(yaw), yaw)
    # robot-core forward at heading h is (sin h, cos h)
    dx, dy = b[0] - a[0], b[1] - a[1]
    worst = max(worst, math.hypot(dx - 0.01 / config.INCH * math.sin(a[2]), dy - 0.01 / config.INCH * math.cos(a[2])))
check("driving forward follows the field heading", worst < 1e-9, f"worst {worst:.1e} in")

# Noise: unbiased, the configured spread, heading wrapped.
truth = field_frame.TruthPose(seed=0)
exact = field_frame.field_from_world(0.5, -0.3, 2.0)
samples = [truth(0.5, -0.3, 2.0) for _ in range(20000)]
dx = [s[0] - exact[0] for s in samples]
dh = [math.degrees(math.atan2(math.sin(s[2] - exact[2]), math.cos(s[2] - exact[2]))) for s in samples]
check("noise x mean ~0, std ~LIDAR_POSE_NOISE_XY",
      abs(statistics.mean(dx)) < 0.005 and abs(statistics.stdev(dx) - config.LIDAR_POSE_NOISE_XY) < 0.005,
      f"mean {statistics.mean(dx):+.4f} std {statistics.stdev(dx):.4f} in")
check("noise heading std ~LIDAR_POSE_NOISE_HEADING",
      abs(statistics.stdev(dh) - config.LIDAR_POSE_NOISE_HEADING) < 0.01,
      f"std {statistics.stdev(dh):.4f} deg")
check("noisy heading wrapped to (-pi, pi]", all(-math.pi < s[2] <= math.pi for s in samples))

print("PASS" if not failures else f"{len(failures)} FAILED")
sys.exit(1 if failures else 0)
