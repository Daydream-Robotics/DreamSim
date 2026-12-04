"""The Optuna search space: which tunable constants a study varies, and over
what range.

Stored as JSON (tuning_search_space.json in the repo root, edited in the
tuning window), by constants.h name:

    {"MPC_Q_U": {"enabled": true, "low": 0.01, "high": 1.0, "log": true}}

Constants missing from the file get defaults from default_entry(), centred
on the value the bridge was built with. Only TUNABLE constants
(scripts/Motion/tunable_constants.py) can be searched.

No Isaac Sim imports.
"""

import json
from pathlib import Path

# Defaults by constant: (low, high, log, enabled). Weights span orders of
# magnitude, so they're searched on a log scale around the built value.
FIXED_RANGES = {
    "MPC_DELTA_U_MAX": (2.0, 12.0, False, True),
    "MPC_DELTA_U_MIN": (-12.0, -2.0, False, True),
    "MPC_A_MAX": (30.0, 250.0, False, True),
    "MPC_A_LAT_MAX": (30.0, 150.0, False, True),
    # Follower distances can game the finish check, so they're off by
    # default.
    "PATH_SEARCH_AHEAD": (2.0, 12.0, False, False),
    "END_TOLERANCE": (0.25, 2.0, False, False),
}
# Searched over value / factor to value * factor, log scale.
LOG_FACTORS = {
    "MPC_P_X": 10.0,
    "MPC_P_Y": 10.0,
    "MPC_P_THETA": 10.0,
    "MPC_Q_U": 10.0,
    "MPC_Q_ZERO_MULT": 4.0,
    "MPC_Q_FINAL_MULT": 4.0,
    "MPC_P_FINAL_MULT": 4.0,
}


def default_entry(name, value):
    """The default range for constant name, built with value."""
    if name in FIXED_RANGES:
        low, high, log, enabled = FIXED_RANGES[name]
    elif value and value > 0:
        factor = LOG_FACTORS.get(name, 4.0)
        low, high, log, enabled = value / factor, value * factor, True, True
    else:
        low, high, log, enabled = 0.0, 1.0, False, False
    return {"enabled": enabled, "low": low, "high": high, "log": log}


def load(path, baseline):
    """The search space in path for the constants in baseline
    ({constant: built value}), filled in from the defaults.
    """
    try:
        stored = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stored = {}
    space = {}
    for name, value in baseline.items():
        entry = default_entry(name, value)
        saved = stored.get(name)
        if isinstance(saved, dict):
            for key in ("low", "high"):
                if key in saved:
                    entry[key] = float(saved[key])
            for key in ("enabled", "log"):
                if key in saved:
                    entry[key] = bool(saved[key])
        space[name] = entry
    return space


def save(path, space):
    Path(path).write_text(
        json.dumps(space, indent=2) + "\n", encoding="utf-8"
    )


def problem(entry):
    """Why entry can't be searched, or None if it's fine."""
    if entry["low"] >= entry["high"]:
        return "low must be below high"
    if entry["log"] and entry["low"] <= 0:
        return "log scale needs low > 0"
    return None


def searched(space):
    """The enabled, valid entries: {constant: entry}."""
    return {
        name: entry for name, entry in space.items()
        if entry["enabled"] and problem(entry) is None
    }


def suggest(trial, space):
    """Ask an Optuna trial for a value of every searched constant.
    Returns {constant: value}.
    """
    return {
        name: trial.suggest_float(
            name, entry["low"], entry["high"], log=entry["log"]
        )
        for name, entry in searched(space).items()
    }


def clipped(space, values):
    """values ({constant: value}) clipped into each searched range, e.g.
    the built values to enqueue as a study's first trial.
    """
    result = {}
    for name, entry in searched(space).items():
        if name in values:
            result[name] = min(max(values[name], entry["low"]), entry["high"])
    return result
