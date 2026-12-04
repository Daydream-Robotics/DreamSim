"""Run robot-core's MPC over a JerryIO file without Isaac Sim.

Drives the same autonomous.py and drivetrain_model.py physics as
drive_controller.py, on a flat 2D rigid body: no PhysX, collisions, walls or
tipping. A quick check after changing robot-core or the drivetrain model.

usage (from the repo root, after scripts\\build_native.bat):
    python scripts/Motion/test_mpc_bridge.py [--set name=value ...]
        [path.jerryio.txt ...]

With no files it runs config.MPC_PATH_FILE. Each --set overrides an MPC
parameter on top of config.MPC_TUNING, e.g. --set q_u=0.5 (names in
mpc_bridge.PARAM_NAMES). The constraint log goes to
config.MPC_CONSTRAINT_FILE, as in Isaac Sim.
"""

import math
import sys
from pathlib import Path

import autonomous
import drivetrain_config as config
import drivetrain_model as model
import trial_metrics
import tunable_constants


# Offline-only safety net for robot-core's end-of-path check, which finishes
# only once the closest path sample is within END_TOLERANCE of the end. That
# sample only moves forward, so a robot that swings wide near the end and
# turns back never finishes, and the MPC can then drive it off at full
# voltage. Once robot-core's distance left along the path is under
# END_SAFETY_REMAINING, this also finishes the path when the robot is moving
# away from the end point again (by END_SAFETY_RETREAT from its closest), or
# is past the line through the end square to the path and within
# END_SAFETY_LATERAL of the path's line beyond the end. It runs after
# robot-core's own check each control step, so normal finishes are unchanged.
# TODO(robot-core): replace this with the real fixes in PathFollower / the
# MPC: (1) don't let the reference collapse onto the end point near the end
# (extend it along the final heading, or linearize about the predicted
# trajectory), and (3) a runaway guard (stop when far off the path or
# turned 90+ deg away near the end). Then remove this safety net.
END_SAFETY_REMAINING = 3.0  # in
END_SAFETY_RETREAT = 0.25  # in
END_SAFETY_LATERAL = 6.0  # in


def past_end(samples, x, y):
    """True if (x, y) in is past the line through the path's end square to
    it, and within END_SAFETY_LATERAL of the path's line beyond the end.
    """
    end_x, end_y = samples[-1][:2]
    # final direction of travel along the path, from a few samples back
    back_x, back_y = samples[max(0, len(samples) - 5)][:2]
    length = math.hypot(end_x - back_x, end_y - back_y)
    if length < 1e-9:
        return False
    along_x, along_y = (end_x - back_x) / length, (end_y - back_y) / length
    past = (x - end_x) * along_x + (y - end_y) * along_y
    lateral = abs(-(x - end_x) * along_y + (y - end_y) * along_x)
    return past >= 0.0 and lateral <= END_SAFETY_LATERAL


class OfflineAutonomous(autonomous.Autonomous):
    """autonomous.Autonomous with the end-of-path safety net above."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._paths = {}  # path index -> (samples, polyline length in)
        self._closest = {}  # nearest the robot has been to each path's end (in)

    def _control(self, x, y, heading, omega_left, omega_right):
        # robot-core's own check goes first; only a path it left running is
        # checked here
        result = self.results[-1]
        super()._control(x, y, heading, omega_left, omega_right)
        if self.done or result.finished or result is not self.results[-1]:
            return
        if result.index not in self._paths:
            samples = self.bridge.samples(result.index)
            length = sum(
                math.dist(a[:2], b[:2]) for a, b in zip(samples, samples[1:])
            )
            self._paths[result.index] = (samples, length)
        samples, length = self._paths[result.index]
        tracking = self.bridge.tracking()
        if tracking is None:
            return
        remaining = length * (1.0 - tracking[2])
        distance = math.hypot(x - samples[-1][0], y - samples[-1][1])
        closest = self._closest.get(result.index, math.inf)
        self._closest[result.index] = min(closest, distance)

        # both need robot-core's progress near the end, or a path that ends
        # where it starts (a loop) would finish at once
        if remaining > END_SAFETY_REMAINING:
            return
        turned_back = distance > closest + END_SAFETY_RETREAT
        if turned_back or past_end(samples, x, y):
            self.log(
                f"Path {result.index}: safety net finished it at "
                f"({x:.1f}, {y:.1f}) in, {remaining:.2f} in short along the "
                "path; robot-core's end check didn't."
            )
            # brakes after the last path; the brake is queued after this
            # step's command, so it's the one applied
            self._finish_path(result)


def run(path_file, overrides):
    """Drive every path in path_file. Returns an autonomous.TrialResult."""
    run = OfflineAutonomous(
        path_file, log=lambda line: print("  " + line), overrides=overrides
    )
    x, y, heading = run.start_pose()

    # World frame: metres, Isaac Sim yaw (0 along +x, anticlockwise).
    pos_x, pos_y = x * config.INCH, y * config.INCH
    yaw = model.yaw_from_heading(heading)
    vel_x = vel_y = yaw_rate = 0.0
    dt = 1.0 / config.PHYSICS_STEPS_PER_SECOND
    inertia = config.ROBOT_INERTIA[2]

    applied = (0.0, 0.0, True)
    while not (run.done and applied[:2] == (0.0, 0.0)):
        forward = vel_x * math.cos(yaw) + vel_y * math.sin(yaw)
        sideways = -vel_x * math.sin(yaw) + vel_y * math.cos(yaw)
        omega_left, omega_right = model.wheel_speeds(forward, yaw_rate)
        applied = run.physics_step(
            pos_x / config.INCH, pos_y / config.INCH,
            model.heading_from_yaw(yaw), omega_left, omega_right,
            sideways_speed=sideways / config.INCH,
        )

        force_x, force_y, torque = model.drive_wrench(
            applied[0], applied[1], forward, sideways, yaw_rate, dt,
            applied[2],
        )
        accel_x = (force_x * math.cos(yaw) - force_y * math.sin(yaw))
        accel_y = (force_x * math.sin(yaw) + force_y * math.cos(yaw))
        vel_x += accel_x / config.ROBOT_MASS * dt
        vel_y += accel_y / config.ROBOT_MASS * dt
        yaw_rate += torque / inertia * dt
        pos_x += vel_x * dt
        pos_y += vel_y * dt
        yaw += yaw_rate * dt

    run.close()
    return autonomous.TrialResult(
        run.outcome, path_file, params=run.params, results=run.results,
        path_count=run.path_count,
    )


def main():
    args = sys.argv[1:]
    overrides = tunable_constants.runtime_overrides()
    files = []
    while args:
        arg = args.pop(0)
        if arg == "--set":
            if not args or "=" not in args[0]:
                sys.exit("--set needs name=value, e.g. --set q_u=0.5")
            name, value = args.pop(0).split("=", 1)
            overrides[name.strip()] = float(value)
        else:
            files.append(Path(arg))
    files = files or [config.MPC_PATH_FILE]
    print(
        f"Brake mode {config.DRIVE_BRAKE_MODE}, sideways friction "
        f"{config.WHEEL_SIDEWAYS_FRICTION}, inertia scale "
        f"{config.ROBOT_INERTIA_SCALE}, {config.PHYSICS_STEPS_PER_SECOND} "
        "physics steps/s"
    )
    for path_file in files:
        print(f"{path_file.name}:")
        trial = run(path_file, overrides)
        results = trial.results
        finished = sum(result.finished for result in results)
        failed = sum(result.failed_solves for result in results)
        worst = max(result.worst_off_path for result in results)
        print(
            f"  {finished}/{len(results)} paths finished, worst {worst:.2f} "
            f"in off the path, {failed} failed solves"
        )
        objective = trial_metrics.load_objective(config.TUNING_OBJECTIVE_FILE)
        values, outcome = trial.metrics()
        result_score = trial_metrics.score(values, outcome, objective)
        for line in trial_metrics.describe(values, outcome, result_score):
            print("  " + line)


if __name__ == "__main__":
    main()
