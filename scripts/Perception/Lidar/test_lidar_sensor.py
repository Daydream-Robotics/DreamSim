"""Check lidar_sensor.py's sweeps without Isaac Sim.

Casts the same ray ring lidar_sensor.SimLidars authors against a square
field (walls at +/-FIELD_HALF in) in plain Python, while the robot drives and
turns, and feeds it to SweepAssembler. Then rebuilds every point the way
robot-core does (LidarTransform: mount offset plus the ray at psi + bearing,
clockwise from forward), places it with the true pose at the point's stamp,
and checks it lands on a wall. Also checks the sweep rate, point counts,
stamps, that a wall on the robot's left reads bearing -90 deg (+90 on
the right), and that the bearings looking across the robot are dropped.

usage (from the repo root): python scripts/Perception/Lidar/test_lidar_sensor.py
"""

import math
import random
import sys

from pathlib import Path

# scripts/Motion (config, model) and scripts/Perception(/Lidar) on the path
_SCRIPTS = Path(__file__).resolve().parents[2]
for _folder in ("Motion", "Perception", "Perception/Lidar"):
    sys.path.insert(0, str(_SCRIPTS / _folder))

import drivetrain_config as config
import drivetrain_model as model
import lidar_sensor as lidar

FIELD_HALF = 72.0  # in, a 12 ft field
DT = 1.0 / config.PHYSICS_STEPS_PER_SECOND


def pose_at(t):
    """True robot pose at time t (s): (x in, y in, heading rad), robot-core
    field frame, heading 0 along +y and clockwise positive. Drives a loop
    while turning, to exercise the per-point stamps.
    """
    x = 30.0 * math.sin(0.6 * t)
    y = 20.0 * math.sin(0.9 * t)
    heading = 1.5 * t  # rad/s, about 86 deg/s
    return x, y, heading


def cast(origin, direction):
    """Distance (in) from origin to the field walls along direction."""
    best = math.inf
    for axis in (0, 1):
        if abs(direction[axis]) < 1e-12:
            continue
        for wall in (-FIELD_HALF, FIELD_HALF):
            t = (wall - origin[axis]) / direction[axis]
            if t > 1e-9:
                best = min(best, t)
    return best


def body_to_world(pose, forward, left):
    """Robot body (forward, left) offset to a world (x, y) offset, using
    Isaac Sim's yaw (anticlockwise from +x), as the physics does.
    """
    yaw = model.yaw_from_heading(pose[2])
    return (forward * math.cos(yaw) - left * math.sin(yaw),
            forward * math.sin(yaw) + left * math.cos(yaw))


def ring_depths(mount, pose, samples):
    """What the PhysX ring returns (m) for a mount at a pose."""
    fwd, left = lidar.body_position(mount)
    ox, oy = body_to_world(pose, fwd / config.INCH, left / config.INCH)
    origin = (pose[0] + ox, pose[1] + oy)
    depths = []
    for k in range(samples):
        df, dl = lidar.body_direction(mount, lidar.sample_bearing(k, samples))
        direction = body_to_world(pose, df, dl)
        distance = cast(origin, direction)
        depths.append(min(distance * config.INCH, config.LIDAR_MAX_RANGE))
    return depths


def rebuild(mount, point, pose):
    """robot-core's view of a point: robot frame (x right, y forward) from
    the mount, then field frame from the pose at its stamp.
    """
    angle = mount["psi_rad"] + point.bearing_rad
    rx = mount["x_in"] + point.range_in * math.sin(angle)
    ry = mount["y_in"] + point.range_in * math.cos(angle)
    # robot frame to field: heading clockwise from +y
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return (pose[0] + rx * c + ry * s, pose[1] - rx * s + ry * c)


def run(duration, noise_in, check_left=False):
    n = config.LIDAR_SAMPLES_PER_SWEEP
    failures = []
    for i, mount in enumerate(config.LIDAR_MOUNTS):
        assembler = lidar.SweepAssembler(
            mount["sensor_id"], n, config.LIDAR_SWEEP_PERIOD,
            phase=config.LIDAR_PHASES[i % len(config.LIDAR_PHASES)],
            noise_in=noise_in, rng=random.Random(i), mount=mount,
        )
        static = check_left
        scans = []
        t_prev = 0.0
        steps = round(duration / DT)
        for step in range(1, steps + 1):
            t = step * DT
            pose = (0.0, 0.0, 0.0) if static else pose_at(t)
            scans += assembler.add_step(
                t_prev, t, ring_depths(mount, pose, n), config.LIDAR_MAX_RANGE
            )
            t_prev = t

        label = f"sensor {mount['sensor_id']}"
        expected = duration / config.LIDAR_SWEEP_PERIOD
        print(f"  {label}: {len(scans)} sweeps in {duration:g} s "
              f"(~{expected:.0f} possible, first partial one dropped), "
              f"{min(len(s.points) for s in scans)}-"
              f"{max(len(s.points) for s in scans)} points per sweep")
        if len(scans) < expected - 2:
            failures.append(f"{label}: only {len(scans)} sweeps")
        # the quarter looking across the robot never returns
        open_samples = n - sum(assembler.masked)
        if any(lidar.blocked(mount, p.bearing_rad)
               for s in scans for p in s.points):
            failures.append(f"{label}: a point in a blocked bearing range")
        if noise_in == 0.0 and any(len(s.points) != open_samples for s in scans):
            failures.append(f"{label}: sweeps should have {open_samples} points")

        worst = 0.0
        for scan in scans:
            period = (scan.t_end_us - scan.t_start_us) / 1e6
            if abs(period - config.LIDAR_SWEEP_PERIOD) > 1e-3:
                failures.append(f"{label}: sweep period {period:.4f} s")
            stamps = [p.stamp_us for p in scan.points]
            if stamps != sorted(stamps):
                failures.append(f"{label}: stamps out of order")
            if stamps[0] < scan.t_start_us or stamps[-1] >= scan.t_end_us:
                failures.append(f"{label}: stamp outside its sweep")
            for p in scan.points:
                if not -math.pi < p.bearing_rad <= math.pi:
                    failures.append(f"{label}: bearing {p.bearing_rad}")
                # pose at the point's own stamp, as deskew would use it
                pose = (0.0, 0.0, 0.0) if static else pose_at(p.stamp_us / 1e6)
                x, y = rebuild(mount, p, pose)
                off_wall = min(abs(abs(x) - FIELD_HALF),
                               abs(abs(y) - FIELD_HALF))
                worst = max(worst, off_wall)
        print(f"  {label}: worst rebuilt point {worst:.3f} in off a wall")
        # points are placed with the pose at their own stamp, so only noise
        # moves them off the walls
        limit = 4.0 * noise_in + 0.01
        if worst > limit:
            failures.append(f"{label}: a point {worst:.2f} in off the walls")

        if check_left:
            # robot at the origin facing +y: its left is -x, so bearing -90
            # deg hits the wall at x = -FIELD_HALF. A sensor whose left looks
            # across the robot (blocked) checks its right instead: +90 deg,
            # the wall at x = +FIELD_HALF.
            if lidar.blocked(mount, -math.pi / 2):
                side, target, expected = "right", math.pi / 2, FIELD_HALF - mount["x_in"]
            else:
                side, target, expected = "left", -math.pi / 2, mount["x_in"] + FIELD_HALF
            point = min(scans[-1].points,
                        key=lambda p: abs(p.bearing_rad - target))
            print(f"  {label}: bearing {math.degrees(point.bearing_rad):.2f} "
                  f"deg reads {point.range_in:.2f} in (wall on the {side} at "
                  f"{expected:.2f} in)")
            if (abs(point.bearing_rad - target) > 0.02
                    or abs(point.range_in - expected) > 0.5):
                failures.append(f"{label}: {side} wall reads {point.range_in}")
    return failures


def main():
    print(f"{config.LIDAR_NUM_SENSORS} sensors, "
          f"{config.LIDAR_SAMPLES_PER_SWEEP} samples per "
          f"{config.LIDAR_SWEEP_PERIOD * 1000:g} ms sweep, mounts "
          + ", ".join(f"({m['x_in']:g}, {m['y_in']:g}) in psi "
                      f"{math.degrees(m['psi_rad']):g} deg"
                      for m in config.LIDAR_MOUNTS))
    failures = []
    print("Static robot, no noise (bearing convention):")
    failures += run(0.5, 0.0, check_left=True)
    print("Driving and turning, no noise:")
    failures += run(3.0, 0.0)
    print(f"Driving and turning, {config.LIDAR_RANGE_NOISE} in noise:")
    failures += run(3.0, config.LIDAR_RANGE_NOISE)
    if failures:
        print("FAILED:\n  " + "\n  ".join(dict.fromkeys(failures)))
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
