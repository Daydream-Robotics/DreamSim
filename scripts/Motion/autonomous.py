"""Runs a JerryIO file's paths with robot-core's MPC, a physics step at a time.

Mirrors robot-core's Autonomous::run (jetson-nano/src/autonomous): paths run
back to back, the MPC solves every control period, each command is applied
MPC_COMMAND_DELAY after its solve, and the drive stops when a path finishes.
Shared by drive_controller.py (Isaac Sim) and test_mpc_bridge.py (offline),
so both behave the same. No Isaac Sim imports.

Poses here are robot-core's: field frame, inches, heading 0 along +y and
pi/2 along +x (clockwise).
"""

import math

import drivetrain_config as config
import mpc_bridge
import mpc_constraints
import trial_metrics
import tunable_constants


class PathResult:
    """How one path went."""

    def __init__(self, index):
        self.index = index
        self.steps = 0
        self.worst_off_path = 0.0
        self.final_off_path = 0.0
        self.failed_solves = 0
        self.finished = False
        self.metrics = trial_metrics.PathMetrics()

    @property
    def time(self):
        return self.steps / config.PHYSICS_STEPS_PER_SECOND

    def summary(self):
        outcome = "finished" if self.finished else "NOT FINISHED"
        return (
            f"Path {self.index} {outcome} in {self.time:.2f} s: worst "
            f"{self.worst_off_path:.2f} in off the path, "
            f"{self.final_off_path:.2f} in off at the end, "
            f"{self.failed_solves} failed solves"
        )


FINISHED = "finished"
TIMED_OUT = "timed out"
STUCK = "stuck"
BRIDGE_ERROR = "bridge error"


class TrialResult:
    """How one trial (an autonomous run started by run_trial) ended.

    status is FINISHED, TIMED_OUT, STUCK or BRIDGE_ERROR from the run, or
    "tipped", "cancelled" or "error" when it was stopped from outside;
    reason says why for the last three. params are the bridge values it ran
    with (robot-core's plus overrides), results its PathResults, path_count
    the number of paths in the file.
    """

    def __init__(self, status, path_file, params=None, results=(),
                 reason="", path_count=1):
        self.status = status
        self.reason = reason
        self.path_file = path_file
        self.params = dict(params or {})
        self.results = list(results)
        self.path_count = path_count

    @property
    def finished(self):
        return self.status == FINISHED

    def metrics(self):
        """(values by trial_metrics.METRIC_KEYS, outcome dict)."""
        return trial_metrics.compute(
            self.results, self.path_count, self.finished
        )

    def score(self, objective):
        """trial_metrics.Score of this trial under objective."""
        values, outcome = self.metrics()
        return trial_metrics.score(values, outcome, objective)

    @property
    def time(self):
        return sum(result.time for result in self.results)

    def summary(self):
        text = f"Trial {self.status}"
        if self.reason:
            text += f" ({self.reason})"
        if self.results:
            worst = max(result.worst_off_path for result in self.results)
            text += (
                f" in {self.time:.2f} s: worst {worst:.2f} in off the path, "
                f"{self.results[-1].final_off_path:.2f} in off at the end"
            )
        return text


class Autonomous:
    """Follows every path in a JerryIO file in order.

    Once done, outcome is FINISHED, TIMED_OUT, STUCK or BRIDGE_ERROR.
    """

    def __init__(self, path_file, log=print, overrides=None, timeout=None):
        """overrides: MPC parameters instead of robot-core's (a dict by
        mpc_bridge.PARAM_NAMES); None uses
        tunable_constants.runtime_overrides(). timeout: seconds per path
        before giving up; None uses config.MPC_PATH_TIMEOUT.
        """
        self.log = log
        self.path_file = path_file
        self.timeout = (
            config.MPC_PATH_TIMEOUT if timeout is None else timeout
        )
        if overrides is None:
            overrides = tunable_constants.runtime_overrides()
        self.bridge = mpc_bridge.MpcBridge(path_file, overrides)
        if overrides:
            defaults = mpc_bridge.default_params()
            changes = ", ".join(
                f"{name} {defaults[name]:g} -> {value:g}"
                for name, value in overrides.items()
            )
            self.log(f"MPC tuning (sim only): {changes}")
        self.constraint_log = mpc_constraints.open_log(self.bridge)
        self.params = self.bridge.params
        # Kept so results can be built after the bridge is closed.
        self.path_count = self.bridge.path_count
        self.results = []
        self.done = False
        self.outcome = None
        self._last_heading_error = 0.0
        self._step = 0
        # (physics step to apply at, v_left, v_right, brake)
        self._pending = []
        self._applied = (0.0, 0.0, True)
        # Where the robot last moved from: (step, x, y, heading).
        self._still_since = None
        self._start_path(0)

    def start_pose(self):
        """Where the robot must start: (x in, y in, heading rad)."""
        return self.bridge.start_pose()

    def close(self):
        if self.constraint_log is not None:
            self.constraint_log.close()
        self.bridge.close()

    def physics_step(self, x, y, heading, omega_left, omega_right,
                     sideways_speed=None):
        """Advance one physics step from the robot's current state.

        sideways_speed (in/s, robot frame) is only recorded for the trial
        metrics. Returns (v_left, v_right, brake) to apply this step.
        """
        if not self.done and self._step % config.STEPS_PER_CONTROL_PERIOD == 0:
            self._control(x, y, heading, omega_left, omega_right)

        while self._pending and self._pending[0][0] <= self._step:
            self._applied = self._pending.pop(0)[1:]

        if not self.done:
            result = self.results[-1]
            result.steps += 1
            if sideways_speed is not None:
                result.metrics.physics_step(sideways_speed)
            limit = self.timeout * config.PHYSICS_STEPS_PER_SECOND
            if result.steps > limit:
                self._end_metrics(result)
                self._log_result(result)
                self.log("Autonomous stopped: path timed out.")
                self.done = True
                self.outcome = TIMED_OUT
                self._stop_drive()
            elif self._stuck(x, y, heading):
                self._end_metrics(result)
                self._log_result(result)
                self.log(
                    f"Autonomous stopped: stuck, no movement for "
                    f"{config.MPC_STUCK_TIME:g} s."
                )
                self.done = True
                self.outcome = STUCK
                self._stop_drive()
        self._step += 1
        return self._applied

    def _stuck(self, x, y, heading):
        """True once the robot hasn't moved or turned for
        config.MPC_STUCK_TIME.
        """
        still = self._still_since
        if still is not None:
            _, x0, y0, heading0 = still
            turn = math.degrees(abs(math.atan2(
                math.sin(heading - heading0), math.cos(heading - heading0)
            )))
            if (math.hypot(x - x0, y - y0) <= config.MPC_STUCK_DISTANCE
                    and turn <= config.MPC_STUCK_TURN):
                limit = config.MPC_STUCK_TIME * config.PHYSICS_STEPS_PER_SECOND
                return self._step - still[0] >= limit
        self._still_since = (self._step, x, y, heading)
        return False

    def _start_path(self, index):
        self.bridge.set_path(index)
        self.results.append(PathResult(index))
        if self.constraint_log is not None:
            self.constraint_log.start_path()

    def _heading_error(self, heading):
        """(heading error deg, progress 0-1) at the matched path point."""
        tracking = self.bridge.tracking()
        if tracking is None:
            return 0.0, 0.0
        path_heading, _, progress, reversed_path = tracking
        error = trial_metrics.heading_error(
            heading, path_heading, reversed_path
        )
        return error, progress

    def _end_metrics(self, result, progress=None):
        """Record where a path ended, from the last control step."""
        result.metrics.finish(
            result.final_off_path, self._last_heading_error, progress
        )

    def _log_result(self, result):
        self.log(result.summary())
        if self.constraint_log is not None:
            self.log(self.constraint_log.tally.summary())

    def _finish_path(self, result):
        """Mark result's path finished, then start the next path or end the
        run. Returns True if another path started.
        """
        result.finished = True
        self._end_metrics(result, progress=1.0)
        self._log_result(result)
        # Like robot-core, the drive keeps its last command into the next
        # path, and stops only after the last one.
        if result.index + 1 < self.bridge.path_count:
            self._start_path(result.index + 1)
            return True
        self._stop_drive()
        self.done = True
        self.outcome = FINISHED
        self.log("Autonomous complete.")
        return False

    def _stop_drive(self):
        """Brake to 0 V (PathFollower::stop), so the next path resets."""
        self.bridge.stop()
        self._send(0.0, 0.0, brake=True)

    def _send(self, v_left, v_right, brake=False):
        apply_at = self._step + config.STEPS_OF_COMMAND_DELAY
        self._pending.append((apply_at, v_left, v_right, brake))

    def _control(self, x, y, heading, omega_left, omega_right):
        # Like Autonomous::run, the next path starts in the same control
        # step the previous one finishes.
        while True:
            status, v_left, v_right, _, off_path = self.bridge.step(
                x, y, heading, omega_left, omega_right,
                config.MPC_BATTERY_VOLTS,
            )
            result = self.results[-1]
            result.worst_off_path = max(result.worst_off_path, off_path)
            result.final_off_path = off_path
            self._last_heading_error, progress = self._heading_error(heading)

            if status == mpc_bridge.FINISHED:
                if self._finish_path(result):
                    continue
                return

            if status == mpc_bridge.ERROR:
                self._end_metrics(result)
                self.log("Autonomous stopped: MPC bridge error.")
                self.done = True
                self.outcome = BRIDGE_ERROR
                self._stop_drive()
                return

            result.metrics.control_step(
                off_path, self._last_heading_error, v_left, v_right,
                progress, self.params["v_max"],
            )
            if status == mpc_bridge.SOLVE_FAILED:
                result.failed_solves += 1
            elif self.constraint_log is not None:
                self.constraint_log.record(
                    self._step / config.PHYSICS_STEPS_PER_SECOND,
                    result.index, x, y, heading, off_path,
                )
            self._send(v_left, v_right)
            return
