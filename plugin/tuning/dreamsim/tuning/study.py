"""Runs an Optuna study in Isaac Sim, one trial at a time.

Each trial asks Optuna for constants (search_space.suggest), runs them with
the drive controller's run_trial, scores the result with the objective
(scripts/Motion/trial_metrics.py) and tells Optuna the score (lower is
better). The next trial starts from that callback, which run_trial always
delivers on an app update, so the study runs inside Isaac Sim's normal loop
and the UI stays responsive.

Studies are saved as Optuna journal files (tuning_studies/<name>.log in the
repo root), so a study with the same name continues where it stopped. Not
SQLite: that goes through SQLAlchemy and alembic, and Isaac Sim bundles an
old SQLAlchemy (1.4) that the alembic Optuna installs can't use. A new
study's first trial is the built (robot-core) values, as a reference.

Optuna is installed into Isaac Sim's Python by extension.toml
([python.pipapi]).
"""

import warnings

import carb

SAMPLERS = ("TPE", "GP", "CMA-ES", "Random")


def _tpe(optuna, seed):
    # multivariate models the constants jointly (they interact); Optuna
    # still marks it experimental, so silence that warning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        return optuna.samplers.TPESampler(seed=seed, multivariate=True)


def open_storage(storage_dir, name):
    """The journal storage for study name (creating its file)."""
    from optuna.storages import JournalStorage
    from optuna.storages.journal import (
        JournalFileBackend,
        JournalFileOpenLock,
    )

    storage_dir.mkdir(parents=True, exist_ok=True)
    journal = str(storage_dir / f"{name}.log")
    # The open lock works everywhere; Optuna's default symlink lock needs
    # symlink rights on Windows.
    return JournalStorage(JournalFileBackend(
        journal, lock_obj=JournalFileOpenLock(journal)
    ))


def best_trial(study):
    """The best scored trial, feasible ones first (None if none)."""
    scored = [t for t in study.trials if t.value is not None]
    feasible = [t for t in scored if t.user_attrs.get("feasible", True)]
    pool = feasible or scored
    return min(pool, key=lambda t: t.value) if pool else None


def load_best(storage_dir, name):
    """(best trial or None, error message or None) of a saved study."""
    if not (storage_dir / f"{name}.log").exists():
        return None, f"No study called '{name}' in {storage_dir}."
    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.load_study(
            study_name=name, storage=open_storage(storage_dir, name)
        )
    except Exception as error:  # noqa: BLE001 - shown in the window
        return None, f"Couldn't open study '{name}': {error}"
    trial = best_trial(study)
    if trial is None:
        return None, f"Study '{name}' has no scored trials yet."
    return trial, None


def make_sampler(optuna, name, seed):
    """An Optuna sampler by name, and a note if it had to fall back."""
    if name == "GP":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter(
                    "ignore", optuna.exceptions.ExperimentalWarning
                )
                return optuna.samplers.GPSampler(seed=seed), ""
        except ImportError as error:
            note = f"GP needs torch and scipy ({error}); using TPE"
            return _tpe(optuna, seed), note
    if name == "CMA-ES":
        try:
            return optuna.samplers.CmaEsSampler(seed=seed), ""
        except ImportError as error:
            note = f"CMA-ES needs cmaes ({error}); using TPE"
            return _tpe(optuna, seed), note
    if name == "Random":
        return optuna.samplers.RandomSampler(seed=seed), ""
    return _tpe(optuna, seed), ""


class StudyRunner:
    """One Optuna study driven through the drive controller.

    on_update() is called whenever the status changes; read status_lines.
    """

    def __init__(self, on_update, on_finish=None):
        self.on_update = on_update
        # on_finish(study) when a study stops for any reason.
        self.on_finish = on_finish
        self.study = None
        self.running = False
        self.status_lines = ["No study running."]
        self._trial = None
        self._constants = {}
        self._stopping = False

    def start(self, *, name, storage_dir, sampler_name, n_trials, seed,
              space, baseline, get_controller, path_file, timeout,
              load_objective, metrics, tunable):
        """Start (or continue) the study called name. Returns an error
        message, or None once it's running.

        space: search space (search_space.load); baseline: {constant:
        built value}; get_controller(): the drive controller or None;
        load_objective(): the current objective; metrics, tunable: the
        trial_metrics and tunable_constants modules.
        """
        if self.running:
            return "A study is already running."
        from . import search_space

        searched = search_space.searched(space)
        if not searched:
            return "Nothing to search: tick at least one constant."
        try:
            import optuna
        except ImportError as error:
            return (
                f"Optuna isn't installed ({error}). Re-enable the tuning "
                "extension with internet access so Isaac Sim installs it."
            )
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        try:
            storage = open_storage(storage_dir, name)
        except Exception as error:  # noqa: BLE001 - shown in the window
            return f"Couldn't open the study file for '{name}': {error}"
        sampler, note = make_sampler(optuna, sampler_name, seed)
        try:
            self.study = optuna.create_study(
                study_name=name, storage=storage, direction="minimize",
                sampler=sampler, load_if_exists=True,
            )
        except Exception as error:  # noqa: BLE001 - shown in the window
            return f"Couldn't open the study: {error}"
        if not self.study.trials:
            # A reference: robot-core's values (clipped into the ranges).
            self.study.enqueue_trial(
                search_space.clipped(space, baseline)
            )

        self._space = space
        self._search_space = search_space
        self._get_controller = get_controller
        self._path_file = path_file
        self._timeout = timeout
        self._load_objective = load_objective
        self._metrics = metrics
        self._tunable = tunable
        self._target = n_trials
        self._done = 0
        self._note = note
        self._stopping = False
        self.running = True
        self._next()
        return None

    def stop(self):
        """Stop after cancelling the trial in progress (it isn't scored)."""
        if not self.running:
            return
        self._stopping = True
        controller = self._get_controller()
        if controller is not None and self._trial is not None:
            controller.discard_pending_autonomous("study stopped")
            controller.cancel_autonomous("study stopped")
        else:
            self._finish("Stopped.")

    def _next(self):
        if not self.running:
            return
        if self._stopping:
            self._finish("Stopped.")
            return
        if self._done >= self._target:
            self._finish(f"Done: {self._done} trials.")
            return
        controller = self._get_controller()
        if controller is None:
            self._finish("Stopped: the drive controller isn't loaded.")
            return

        self._trial = self.study.ask()
        self._constants = self._search_space.suggest(self._trial, self._space)
        overrides = self._tunable.to_params(self._constants)
        # Before starting: the result may arrive before run_trial returns.
        self._update(f"Trial {self._trial.number} running "
                     f"({self._done + 1}/{self._target} this session)...")
        started = controller.run_trial(
            self._on_result, overrides=overrides,
            path_file=self._path_file, timeout=self._timeout,
        )
        if not started:
            self._fail_trial()
            self._finish("Stopped: press Play, the simulation isn't running.")

    def _on_result(self, result):
        if self._trial is None:
            return
        # Stopped from outside the study (keyboard, timeline, reload) or
        # failed to start: don't score it, and stop.
        if result.status in ("cancelled", "error"):
            self._fail_trial()
            reason = "Stopped." if self._stopping else (
                f"Stopped: trial {result.status} ({result.reason})."
            )
            self._finish(reason)
            return

        try:
            values, outcome = self._metrics.compute(
                result.results, result.path_count, result.finished
            )
            score = self._metrics.score(
                values, outcome, self._load_objective()
            )
            trial = self._trial
            # Plain types only: the study file is JSON.
            for key, value in values.items():
                trial.set_user_attr(key, float(value))
            trial.set_user_attr("status", str(result.status))
            trial.set_user_attr("progress", float(outcome["progress"]))
            trial.set_user_attr("feasible", bool(score.feasible))
            trial.set_user_attr(
                "violations", [str(v) for v in score.violations]
            )
            self.study.tell(trial, float(score.total))
            self._trial = None
        except Exception as error:  # noqa: BLE001 - shown in the window
            carb.log_error(f"[MPC tuning] couldn't score a trial: {error}")
            self._fail_trial()
            self._finish(f"Stopped: couldn't score the trial ({error}).")
            return
        self._done += 1
        carb.log_info(
            f"[MPC tuning] trial {trial.number}: score {score.total:.4g} "
            f"({result.status}) {self._constants}"
        )
        self._next()

    def _fail_trial(self):
        if self._trial is None:
            return
        import optuna

        trial, self._trial = self._trial, None
        self.study.tell(trial, state=optuna.trial.TrialState.FAIL)

    def _finish(self, message):
        self.running = False
        self._trial = None
        self._update(message)
        if self.on_finish is not None and self.study is not None:
            try:
                self.on_finish(self.study)
            except Exception as error:  # noqa: BLE001 - UI may be gone
                carb.log_warn(f"[MPC tuning] on_finish failed: {error}")

    def _update(self, message):
        lines = [message]
        if self._note:
            lines.append(self._note)
        if self.study is not None:
            completed = [
                t for t in self.study.trials if t.value is not None
            ]
            lines.append(
                f"Study '{self.study.study_name}': {len(completed)} "
                "scored trials."
            )
            best = best_trial(self.study)
            if best is not None:
                feasible = best.user_attrs.get("feasible", True)
                lines.append(
                    f"Best: trial {best.number}, score {best.value:.4g}"
                    + ("" if feasible else " (infeasible)")
                )
                for name, value in sorted(best.params.items()):
                    lines.append(f"  {name} = {value:.4g}")
        self.status_lines = lines
        try:
            self.on_update()
        except Exception as error:  # noqa: BLE001 - UI may be gone
            carb.log_warn(f"[MPC tuning] status update failed: {error}")
