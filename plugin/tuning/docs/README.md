# DreamSim MPC Tuning

An Isaac Sim extension for tuning robot-core's MPC constants
(`shared/include/config/constants.h` in the robot-core submodule) against the
sim. The physics constants in `scripts/Motion/drivetrain_config.py` stay
fixed while tuning.

## Loading it in Isaac Sim

Add `plugin/` to Isaac Sim's extension search paths once:

1. **Window → Extensions**, then the ☰ menu (top left) → **Settings**.
2. Under **Extension Search Paths**, add the repo's `plugin` folder, e.g.
   `C:\Users\<you>\DreamSim\plugin`.
3. Search the Extensions window for **tuning**, enable **DreamSim MPC
   Tuning**, and tick **Autoload** to have it on at every start.

Or launch with it enabled:

```
C:\isaacsim\isaac-sim.bat --ext-folder C:\Users\<you>\DreamSim\plugin --enable tuning
```

Open the window from **Window → DreamSim → MPC Tuning**.

Kit watches the extension's Python files and reloads the extension when they
change, so edits show up without restarting Isaac Sim.

## Overrides

The window lists every constant in `constants.h` under its `[CATEGORY]`
banner. Constants the sim applies at runtime (`TUNABLE` in
`scripts/Motion/tunable_constants.py`) get a toggle and a value: ticking it
overrides `constants.h` for sim runs from the next autonomous run (P),
without rebuilding. Overrides are saved to `tuning_overrides.json` in the
repo root (gitignored) and never change `constants.h`. Other constants show
why they're locked: physical (shared with the sim's physics or measured),
compile-time (the MPC's horizons) or not simulated.

The window also checks that the built bridge matches `constants.h`, and says
to run `scripts\build_native.bat` if it doesn't.

## Trials

The **Trial** section runs autonomous once, with the current overrides, and
shows how it went: finished, timed out, stuck, tipped, cancelled or failed, with
each path's time and error and the values it ran with.

It needs the drive controller loaded (run `scripts/Motion/drive_controller.py`
in the Script Editor) and the simulation playing. The controller registers
itself in `scripts/Motion/controller_registry.py`; the window starts runs
through `DriveController.run_trial(on_done, overrides, path_file, timeout)`,
which the optimizer will use too. `on_done` gets an
`autonomous.TrialResult`, always on a later app update, never inside a
physics step.

## Studies (Optuna)

Optuna (and `cmaes`) are installed into Isaac Sim's Python by
`config/extension.toml` the first time the extension loads, which needs
internet access.

- **Search space:** which tunable constants a study varies, between low and
  high, on a log or linear scale. Defaults are centred on the built value
  (weights on a log scale); the follower distances are off by default since
  they can game the finish check. Saved to `tuning_search_space.json`
  (gitignored).
- **Study:** runs trials back to back with the Trial section's path and
  timeout, each scored by the Objective (lower is better). Searched values
  go on top of the window's overrides. Samplers: TPE (default), GP (needs
  torch and scipy, otherwise falls back to TPE), CMA-ES, Random. Each study
  is an Optuna journal file, `tuning_studies/<name>.log` (gitignored; not
  SQLite, which clashes with the old SQLAlchemy Isaac Sim bundles); starting
  a study with
  an existing name continues it. A new study's first trial is the built
  values, as a reference. Stop cancels the running trial without scoring
  it; a trial stopped from outside (keyboard, timeline, reload) also stops
  the study.
- **Best trial:** lives in the study's journal file. **Apply best** writes
  the named study's best trial to `tuning_overrides.json` and turns those
  overrides on. Ticking "Apply the best trial as overrides when the study
  stops" (off by default) does it automatically when a study ends. Feasible
  trials win over lower-scoring infeasible ones. `constants.h` is never
  changed: copy the values there once you're happy with them.

A run that hasn't moved 0.5 in or turned 5° for 5 s ends as `stuck`
(`MPC_STUCK_*` in `drivetrain_config.py`) and scores as unfinished.

## Metrics and objective

Every trial records the metrics in `scripts/Motion/trial_metrics.py`: RMS,
worst and end distance off the path, end and RMS heading error, time,
voltage change and reversals, saturation, sideways slip and failed solves,
plus progress along the path. The **Objective** section chooses which count
toward the trial's score and how much (weight and scale per metric),
penalties for not finishing, and constraints (must finish, a worst-error
limit) that mark a trial infeasible. It's saved to `tuning_objective.json`
(gitignored). The score only rates a run; it never changes the MPC. The
offline test (`test_mpc_bridge.py`) prints the same metrics and score.

## Layout

```
plugin/tuning/
├── config/extension.toml      # extension metadata and dependencies
├── dreamsim/tuning/           # Python package (module dreamsim.tuning)
│   ├── __init__.py
│   ├── extension.py           # menu entry and window
│   └── constants_file.py      # parses constants.h by its [CATEGORY] banners
└── docs/README.md
```
