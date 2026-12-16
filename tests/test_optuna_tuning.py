import os
import subprocess
import sys

import pytest

optuna = pytest.importorskip("optuna")
from optuna.trial import FixedTrial, TrialState

from src.pipeline.config import PipelineConfig
from src.pipeline.optuna_spaces import MODELS, boundary_hits, space_for, suggest
from src.pipeline.optuna_storage import open_study, restore, snapshot
from src.pipeline.optuna_tuning import _importance, completed_search, describe, run_trial
from src.pipeline.validation import split_with_all_hours, tuning_partition


def test_tuning_partitions_match_shared_split(hourly_data):
    cfg = PipelineConfig()
    expected, all_hours = split_with_all_hours(hourly_data, cfg.split)
    for index in range(2):
        working, original = tuning_partition(hourly_data, cfg.split, validation=bool(index))
        assert working.equals(expected[index])
        assert original.equals(all_hours[index])


@pytest.mark.parametrize("model", MODELS)
def test_locked_features_and_new_search_bounds(model):
    description = describe(model)
    space = description["spaces"]["cpu"]
    count = space["iterations" if model == "catboost" else "n_estimators"]
    if model == "random_forest":
        assert count["high"] == 600
        assert space["max_depth"]["choices"] == [4, 6, 8, 12, 16, 24, 28, None]
        assert space["min_samples_leaf"]["high"] == 32
        assert space["max_features"]["low"] == 0.3
    else:
        assert count["high"] == 2000
        assert space["learning_rate"]["low"] == 0.01
    assert description["clip_negative"]
    assert space_for(model, "cpu", smoke=True).get("n_estimators", {"high": 8})["high"] == 8


def test_conditional_spaces_and_boundary_hits():
    lgb = space_for("lightgbm", "cpu")
    required = {
        "n_estimators": 2000, "learning_rate": 0.01, "max_depth": 4,
        "num_leaves": 16, "min_child_samples": 5, "subsample": 1,
        "colsample_bytree": 0.8, "reg_alpha_enabled": False, "reg_lambda_enabled": False,
    }
    suggested = suggest(FixedTrial(required), lgb)
    assert suggested["reg_alpha"] == 0 and "reg_alpha_enabled" not in suggested
    assert boundary_hits(suggested, lgb)["num_leaves"]["range"] == [7, 16]
    assert boundary_hits(suggested, lgb)["n_estimators"]["edge"] == "upper"
    for bootstrap, parameter in [("Bayesian", "bagging_temperature"), ("Bernoulli", "subsample")]:
        cat = space_for("catboost", "cuda")
        params = {
            "iterations": 250, "learning_rate": 0.05, "depth": 3, "l2_leaf_reg": 3,
            "bootstrap_type": bootstrap, parameter: 0.8,
        }
        assert suggest(FixedTrial(params), cat) == params
        assert not {"rsm", "random_strength"} & cat.keys()
    cpu_cat = space_for("catboost", "cpu")
    assert cpu_cat["rsm"]["low"] == 0.6
    assert cpu_cat["random_strength"]["high"] == 5


def _evaluate(params):
    params = params or {"x": 0.6, "depth": 5}
    value = (params["x"] - 0.42) ** 2 + params["depth"] / 50
    return [value, value + 0.1, value + 0.2, value + 0.3], params


def test_restart_and_killed_trial_replay(tmp_path):
    space = {"x": {"kind": "float", "low": 0.01, "high": 1.0, "log": True},
             "depth": {"kind": "categorical", "choices": [3, 5, 6]}}
    manifest = {"dataset_sha256": "fixture", "base_config": {"features": True}, "space": space}

    def run(db, begin, end, checkpoint=lambda: None):
        study, storage = open_study(db, "fixture", manifest)
        try:
            if begin == 0:
                run_trial(study, storage, "baseline", 0, space, _evaluate, checkpoint)
            for slot in range(begin, end):
                run_trial(study, storage, "search", slot, space, _evaluate, checkpoint)
            return [(t.params, t.value) for t in completed_search(study)]
        finally:
            storage.remove_session()
            storage.engine.dispose()

    continuous = run(tmp_path / "continuous.db", 0, 15)
    interrupted = tmp_path / "interrupted.db"
    backups = tmp_path / "backup"
    run(interrupted, 0, 11, lambda: snapshot(interrupted, backups))
    child = """
import os, sys
from pathlib import Path
from src.pipeline.optuna_storage import open_study, snapshot
from src.pipeline.optuna_tuning import run_trial
import optuna
db, backups = map(Path, sys.argv[1:])
manifest = optuna.load_study(study_name='fixture', storage=f'sqlite:///{db}').user_attrs['manifest']
study, storage = open_study(db, 'fixture', manifest)
run_trial(study, storage, 'search', 11, manifest['space'],
          lambda params: os._exit(73), lambda: snapshot(db, backups))
"""
    process = subprocess.run(
        [sys.executable, "-c", child, str(interrupted), str(backups)], check=False,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, timeout=30,
    )
    assert process.returncode == 73
    raw = optuna.load_study(study_name="fixture", storage=f"sqlite:///{interrupted}")
    dead = raw.trials[-1]
    assert dead.state == TrialState.RUNNING
    assert dead.params == continuous[11][0]

    # The latest valid checkpoint contains RUNNING, and a damaged newer one is ignored.
    (backups / ("study-99999999999999999999-" + "0" * 64 + ".sqlite3")).write_bytes(b"partial")
    restored = tmp_path / "restored.db"
    with pytest.warns(UserWarning, match="SHA-256"):
        restore(restored, backups)
    assert run(restored, 11, 15) == continuous
    study = optuna.load_study(study_name="fixture", storage=f"sqlite:///{restored}")
    history = study.trials
    assert [t.number for t in history if t.user_attrs["kind"] == "baseline"] == [0]
    assert set(_importance(completed_search(study), space)["global"]) == {"x", "depth"}
    assert [t.number for t in history if t.state == TrialState.FAIL] == [dead.number]
    assert history[dead.number + 1].params == dead.params
    assert len({str(params) for params, _ in continuous}) > 10

    for key, changed in (
        ("dataset_sha256", "different"), ("base_config", {"features": False}),
        ("space", {"x": {"kind": "float", "low": 0.01, "high": 2.0}}),
    ):
        with pytest.raises(ValueError, match=key):
            open_study(restored, "fixture", manifest | {key: changed})


def test_space_edits_are_validated_and_isolated():
    from src.pipeline.optuna_spaces import effective_space, normalize_spaces
    from src.pipeline.optuna_tuning import _study_path

    edits = normalize_spaces({
        "lightgbm": {"max_depth": {"choices": [8, 4]}, "num_leaves": {"low": 8, "step": 2}},
        "catboost": {"bootstrap_type": {"choices": ["Bayesian"]}, "rsm": {"low": 0.7}},
    })
    space = effective_space("lightgbm", "cpu", False, edits)
    assert space["max_depth"]["choices"] == [4, 8]
    assert _study_path("full", "lightgbm", "cpu", space, False).name.startswith("space-")
    assert _study_path("full", "lightgbm", "cpu", space_for("lightgbm", "cpu"), False).name == "cpu"
    cat = effective_space("catboost", "cuda", False, edits)
    assert "subsample" not in cat and "rsm" not in cat
    with pytest.raises(ValueError, match="num_leaves"):
        normalize_spaces({"lightgbm": {"max_depth": {"choices": [4]}, "num_leaves": {"low": 20}}})
    with pytest.raises(ValueError, match="rsm"):
        normalize_spaces({"catboost": {"rsm": {"high": 1.1}}})


def test_auto_backend_requires_a_compatible_comparison():
    from src.pipeline.optuna_device import benchmark_winner

    signature = {"model": "xgboost", "threads": 2, "hardware": {"gpu": "fixture"}}
    candidate = {
        "compatibility": signature, "device": {"requested": "auto"}, "tested_backend": "cuda",
        "results": {"cpu": {"seconds": 1.0}, "cuda": {"seconds": 3.0}},
    }
    assert benchmark_winner(candidate, signature) == "cpu"
    candidate["results"]["cuda"]["seconds"] = 0.5
    assert benchmark_winner(candidate, signature) == "cuda"
    assert benchmark_winner(candidate, signature | {"threads": 1}) is None
    assert benchmark_winner(candidate | {"device": {"requested": "cpu"}}, signature) is None
    assert benchmark_winner(candidate | {"results": {"cpu": {"seconds": 1.0}}}, signature) is None


def test_reference_guard_resolves_symlinks(tmp_path, monkeypatch):
    from src.pipeline.optuna_tuning import ROOT, main

    link = tmp_path / "alias"
    link.symlink_to(ROOT / "results/reference/optuna", target_is_directory=True)
    monkeypatch.setattr(sys, "argv", ["optuna", "--describe", "--output", str(link)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


def test_explicit_checkout_cannot_override_saved_pin(tmp_path):
    from src.notebook_ui.optuna import read_pin

    pin = tmp_path / "pin"
    pin.write_text("a" * 40)
    assert read_pin(pin, "") == "a" * 40
    with pytest.raises(ValueError, match="RUN_NAME"):
        read_pin(pin, "b" * 40)


def test_auto_without_cache_does_not_start_first_model(monkeypatch, tmp_path, capsys):
    import src.pipeline.optuna_tuning as tuning

    monkeypatch.setattr(sys, "argv", ["optuna", "--model", "all", "--device", "auto", "--output", str(tmp_path)])
    monkeypatch.setattr(tuning, "dataset_with_digest", lambda cfg: type("Data", (), {"attrs": {"dataset": {"sha256": "fixture"}}})())
    monkeypatch.setattr(tuning, "hardware_signature", lambda include_gpu: {"cpu": "fixture", "gpu": ""})
    monkeypatch.setattr(tuning, "optimize_model", lambda *args, **kwargs: pytest.fail("Started an unbenchmarked run"))
    with pytest.raises(SystemExit) as exc:
        tuning.main()
    assert exc.value.code == 2
    assert "--benchmark" in capsys.readouterr().err


def test_study_log_keeps_startup_and_appends_on_resume(tmp_path):
    from contextlib import ExitStack
    from io import StringIO
    from src.pipeline.optuna_tuning import StudyLog

    terminal = StringIO()
    for entry in ("first", "resumed"):
        with ExitStack() as stack:
            log = StudyLog(stack)
            stream = log.stream(terminal)
            stream.write(f"{entry} startup\n")
            log.attach(tmp_path)
            stream.write(f"{entry} result\n")
            stream.flush()
    text = (tmp_path / "run.log").read_text()
    assert text.count("--- запуск ---") == 2
    assert "first startup\nfirst result\n" in text
    assert "resumed startup\nresumed result\n" in text
    assert text.replace("\n--- запуск ---\n", "") == terminal.getvalue()


def test_restore_custom_study_outside_last_run_index(tmp_path):
    import json
    from src.notebook_ui.optuna import read_studies, restore_settings
    from src.pipeline.optuna_spaces import effective_space

    base = tmp_path / "full/catboost/cpu"
    custom = base / "space-example"
    edit = {"catboost": {"bootstrap_type": {"choices": ["Bayesian"]}, "depth": {"high": 6}}}
    report = {
        "model": "catboost", "completed_search": 20,
        "manifest": {
            "backend": "cpu", "profile": "full", "threads": 2, "code": {"commit": "a" * 40},
            "space": effective_space("catboost", "cpu", False, edit),
        },
        "counts": {"COMPLETE": 21}, "best": {"cv_rmse": 297.5}, "device_probe": {"requested": "auto"},
    }
    custom.mkdir(parents=True)
    (custom / "report.json").write_text(json.dumps(report))
    default = report | {"manifest": report["manifest"] | {"space": space_for("catboost", "cpu")}}
    (base / "report.json").write_text(json.dumps(default))
    (tmp_path / "run_index.json").write_text('["full/catboost/cpu"]')
    (custom / "launch_settings.json").write_text('{"repository":"repo","branch":"branch","verbose":2}')
    found = dict(read_studies(tmp_path))
    assert set(found) == {base, custom}
    settings = restore_settings(custom, found[custom], "saved-run")
    assert settings.spaces == edit and settings.trials == 20
    assert (settings.device, settings.commit, settings.run_name) == ("cpu", "a" * 40, "saved-run")
    assert (settings.repository, settings.branch, settings.verbose) == ("repo", "branch", 2)
