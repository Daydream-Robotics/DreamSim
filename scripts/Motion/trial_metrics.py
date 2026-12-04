"""Metrics for a trial, and the customizable objective that scores them.

PathMetrics records one path as autonomous.py runs it: every control step
(distance and heading off the path, voltages, progress) and every physics
step (sideways slip). compute() turns a trial's paths into METRICS, and
score() weighs them with an objective into one number, lower is better.

The objective only scores finished runs; it never changes the MPC. It is
stored as JSON (config.TUNING_OBJECTIVE_FILE, edited in the tuning window):

    {"terms": {metric: {"enabled": bool, "weight": w, "scale": s}},
     "unfinished_penalty": p, "infeasible_penalty": q,
     "must_finish": bool, "max_worst_off_path": in (0 = no limit)}

Each enabled term adds weight * value / scale. scale is the value that
counts as one unit of badness (e.g. 1 in of RMS error), so weights compare
across metrics. A run that doesn't finish adds unfinished_penalty * (2 -
progress); breaking a constraint (must_finish, max_worst_off_path) marks it
infeasible and adds infeasible_penalty.

No Isaac Sim imports.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    unit: str
    description: str
    # default objective term
    enabled: bool
    weight: float
    scale: float


METRICS = (
    Metric("rms_off_path", "RMS off path", "in",
           "Root-mean-square distance from the path over the run",
           True, 1.0, 1.0),
    Metric("worst_off_path", "Worst off path", "in",
           "Largest distance from the path", True, 0.5, 3.0),
    Metric("end_error", "End error", "in",
           "Distance off the path where each path finished (mean)",
           True, 0.5, 1.0),
    Metric("end_heading_error", "End heading error", "deg",
           "Heading error where each path finished (mean)",
           True, 0.25, 5.0),
    Metric("rms_heading_error", "RMS heading error", "deg",
           "Root-mean-square heading error against the path over the run",
           False, 0.5, 5.0),
    Metric("time", "Time", "s", "Total time to run every path",
           True, 1.0, 10.0),
    Metric("voltage_change", "Voltage change", "V",
           "Mean voltage change per control step (smoothness)",
           True, 0.25, 1.0),
    Metric("voltage_reversals", "Voltage reversals", "/s",
           "Changes of direction of more than 2 V per second (chatter)",
           False, 0.25, 5.0),
    Metric("saturation", "Saturation", "fraction",
           "Share of control steps with a side at the voltage limit",
           False, 0.25, 0.5),
    Metric("rms_slip", "RMS sideways slip", "in/s",
           "Root-mean-square sideways speed (skidding)", False, 0.5, 5.0),
    Metric("max_slip", "Max sideways slip", "in/s",
           "Largest sideways speed", False, 0.25, 20.0),
    Metric("failed_solves", "Failed solves", "",
           "MPC solves that failed (0 V sent)", True, 1.0, 1.0),
)
METRIC_KEYS = tuple(metric.key for metric in METRICS)
METRICS_BY_KEY = {metric.key: metric for metric in METRICS}

REVERSAL_THRESHOLD = 2.0  # V; smaller wiggles don't count as chatter
SATURATION_MARGIN = 0.05  # V below the limit that still counts as at it


class PathMetrics:
    """Running totals for one path."""

    def __init__(self):
        self.control_steps = 0
        self.off_path_squares = 0.0
        self.heading_squares = 0.0
        self.voltage_change = 0.0
        self.reversals = 0
        self.saturated = 0
        self.progress = 0.0
        self.slip_steps = 0
        self.slip_squares = 0.0
        self.max_slip = 0.0
        self.end_error = None
        self.end_heading_error = None
        self._last_voltages = None
        self._last_changes = (0.0, 0.0)

    def control_step(self, off_path, heading_error, v_left, v_right,
                     progress, v_max):
        """One solved control step. heading_error in degrees."""
        self.control_steps += 1
        self.off_path_squares += off_path * off_path
        self.heading_squares += heading_error * heading_error
        self.progress = max(self.progress, progress)
        if max(abs(v_left), abs(v_right)) >= v_max - SATURATION_MARGIN:
            self.saturated += 1
        if self._last_voltages is not None:
            changes = (
                v_left - self._last_voltages[0],
                v_right - self._last_voltages[1],
            )
            self.voltage_change += (abs(changes[0]) + abs(changes[1])) / 2
            for change, last in zip(changes, self._last_changes):
                if (abs(change) > REVERSAL_THRESHOLD
                        and abs(last) > REVERSAL_THRESHOLD
                        and change * last < 0):
                    self.reversals += 1
            self._last_changes = changes
        self._last_voltages = (v_left, v_right)

    def physics_step(self, sideways_speed):
        """One physics step's sideways speed (in/s)."""
        # Plain float: Isaac Sim's numpy float32 doesn't survive JSON (the
        # Optuna study file).
        sideways_speed = float(sideways_speed)
        self.slip_steps += 1
        self.slip_squares += sideways_speed * sideways_speed
        self.max_slip = max(self.max_slip, abs(sideways_speed))

    def finish(self, off_path, heading_error, progress=None):
        """Where the path ended (finished or stopped)."""
        self.end_error = off_path
        self.end_heading_error = abs(heading_error)
        if progress is not None:
            self.progress = max(self.progress, progress)


def heading_error(robot_heading, path_heading, reversed_path):
    """Signed heading error in degrees, robot against path (both in
    robot-core's convention). On a reversed path the robot faces backwards.
    """
    target = path_heading + (math.pi if reversed_path else 0.0)
    error = robot_heading - target
    return math.degrees(math.atan2(math.sin(error), math.cos(error)))


def compute(results, path_count, finished):
    """METRICS for a trial from its PathResults (each with .metrics,
    .time, .worst_off_path, .final_off_path, .failed_solves).
    path_count is how many paths the file has; paths never started count
    as no progress.
    """
    metrics = [r.metrics for r in results if r.metrics is not None]
    steps = sum(m.control_steps for m in metrics)
    slip_steps = sum(m.slip_steps for m in metrics)
    time = sum(r.time for r in results)
    ends = [m for m in metrics if m.end_error is not None]

    def rms(total, count):
        return math.sqrt(total / count) if count else 0.0

    values = {
        "rms_off_path": rms(sum(m.off_path_squares for m in metrics), steps),
        "worst_off_path": max(
            (r.worst_off_path for r in results), default=0.0
        ),
        "end_error": (
            sum(m.end_error for m in ends) / len(ends) if ends else 0.0
        ),
        "end_heading_error": (
            sum(m.end_heading_error for m in ends) / len(ends)
            if ends else 0.0
        ),
        "rms_heading_error": rms(
            sum(m.heading_squares for m in metrics), steps
        ),
        "time": time,
        "voltage_change": (
            sum(m.voltage_change for m in metrics) / max(steps - 1, 1)
        ),
        "voltage_reversals": (
            sum(m.reversals for m in metrics) / time if time else 0.0
        ),
        "saturation": (
            sum(m.saturated for m in metrics) / steps if steps else 0.0
        ),
        "rms_slip": rms(sum(m.slip_squares for m in metrics), slip_steps),
        "max_slip": max((m.max_slip for m in metrics), default=0.0),
        "failed_solves": float(sum(r.failed_solves for r in results)),
    }
    progress = sum(m.progress for m in metrics) / max(path_count, 1)
    return values, {"finished": finished, "progress": progress}


def default_objective():
    return {
        "terms": {
            metric.key: {
                "enabled": metric.enabled,
                "weight": metric.weight,
                "scale": metric.scale,
            }
            for metric in METRICS
        },
        "unfinished_penalty": 20.0,
        "infeasible_penalty": 100.0,
        "must_finish": True,
        "max_worst_off_path": 0.0,
    }


def load_objective(path):
    """The objective in path, filled in from the defaults (a missing or
    broken file is the defaults).
    """
    objective = default_objective()
    try:
        stored = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return objective
    for key, term in stored.get("terms", {}).items():
        if key in objective["terms"] and isinstance(term, dict):
            for field in ("enabled", "weight", "scale"):
                if field in term:
                    objective["terms"][key][field] = type(
                        objective["terms"][key][field]
                    )(term[field])
    for key in ("unfinished_penalty", "infeasible_penalty",
                "max_worst_off_path"):
        if key in stored:
            objective[key] = float(stored[key])
    if "must_finish" in stored:
        objective["must_finish"] = bool(stored["must_finish"])
    return objective


def save_objective(path, objective):
    Path(path).write_text(
        json.dumps(objective, indent=2) + "\n", encoding="utf-8"
    )


@dataclass
class Score:
    total: float
    terms: dict  # metric -> contribution
    penalty: float
    feasible: bool
    violations: list


def score(values, outcome, objective):
    """Score a trial's metric values (lower is better)."""
    terms = {}
    for key, term in objective["terms"].items():
        if term["enabled"] and key in values and term["scale"] > 0:
            terms[key] = term["weight"] * values[key] / term["scale"]
    penalty = 0.0
    if not outcome["finished"]:
        penalty += objective["unfinished_penalty"] * (
            2.0 - outcome["progress"]
        )
    violations = []
    if objective["must_finish"] and not outcome["finished"]:
        violations.append("didn't finish")
    limit = objective["max_worst_off_path"]
    if limit > 0 and values["worst_off_path"] > limit:
        violations.append(
            f"worst off path {values['worst_off_path']:.2f} > {limit:g} in"
        )
    if violations:
        penalty += objective["infeasible_penalty"]
    return Score(
        total=sum(terms.values()) + penalty,
        terms=terms,
        penalty=penalty,
        feasible=not violations,
        violations=violations,
    )


def describe(values, outcome, result_score=None):
    """Lines for showing a trial's metrics (and score)."""
    lines = []
    for metric in METRICS:
        value = values[metric.key]
        line = f"{metric.label}: {value:.3g} {metric.unit}".rstrip()
        if result_score and metric.key in result_score.terms:
            line += f"  (+{result_score.terms[metric.key]:.3g})"
        lines.append(line)
    lines.append(
        f"Progress: {outcome['progress']:.0%}"
        + ("" if outcome["finished"] else ", not finished")
    )
    if result_score:
        if result_score.penalty:
            lines.append(f"Penalties: +{result_score.penalty:.3g}"
                         + (f" ({'; '.join(result_score.violations)})"
                            if result_score.violations else ""))
        lines.append(
            f"Score: {result_score.total:.4g}"
            + ("" if result_score.feasible else " (infeasible)")
        )
    return lines
