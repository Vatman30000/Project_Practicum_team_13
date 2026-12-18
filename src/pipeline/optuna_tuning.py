"""Последовательный подбор параметров на зафиксированных FE-конфигурациях."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import csv
from dataclasses import replace
from hashlib import sha256
from importlib.metadata import packages_distributions, version
import json
import logging
from pathlib import Path
import platform
import sqlite3
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
import traceback

import numpy as np
import optuna
from optuna.samplers import TPESampler
from optuna.trial import TrialState
from threadpoolctl import threadpool_limits

from .config import CATEGORY_LEVELS, ModelConfig, TuningConfig, config_from_file
from .data import load_dataset
from .models import effective_model_params
from .optuna_device import benchmark, benchmark_winner, choose_backend, hardware_signature, runtime_params
from .optuna_spaces import MODELS, boundary_hits, effective_space, normalize_spaces, space_for, suggest
from .optuna_storage import open_study, restore, snapshot, study_lock
from .run import _configured_pipeline, _evaluate_all_hours, _input_columns, _model_inputs, _model_metrics, _time_range
from .validation import cross_validate, make_time_series_cv, tuning_partition

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
STARTUP_TRIALS = 10


def _json(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _code_version():
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

    digest = sha256()
    for path in sorted((ROOT / "src/pipeline").glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return {"commit": git("rev-parse", "HEAD"), "pipeline_sha256": digest.hexdigest()}


def _environment(model):
    names = ["numpy", "scipy", "pandas", "scikit-learn", "holidays", "kagglehub",
             "optuna", "sqlalchemy", "threadpoolctl"]
    if model == "xgboost":
        names.extend(packages_distributions()["xgboost"])
    elif model != "random_forest":
        names.append(model)
    return {
        "python": platform.python_version(),
        "packages": {name: version(name) for name in sorted(set(names))},
        "sqlite": sqlite3.sqlite_version,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def _config(model, data_path=None):
    cfg = config_from_file(ROOT / "configs/fe_selected" / f"{model}.json")
    if (cfg.model.name != model or cfg.evaluate_test or not cfg.clip_negative
            or cfg.tuning.method != "none" or cfg.split.keep_non_functioning
            or (cfg.split.train_frac, cfg.split.val_frac, cfg.split.cv_splits, cfg.split.cv_gap)
            != (0.7, 0.15, 4, 24)):
        raise ValueError(f"{model}: конфигурация FE не соответствует протоколу Optuna")
    return replace(cfg, data_path=str(data_path) if data_path else cfg.data_path)


def dataset_with_digest(cfg):
    raw = load_dataset(cfg.data_path, cfg.dataset, target=cfg.target)
    reference = json.loads((ROOT / "results/reference/feature_selection.json").read_text())
    actual = raw.attrs["dataset"]["sha256"]
    if actual != reference["dataset_sha256"]:
        raise ValueError(f"CSV SHA-256: получен {actual}, ожидался {reference['dataset_sha256']}")
    return raw


def describe(model):
    cfg = _config(model)
    num, cat = _input_columns(cfg)
    template = _configured_pipeline(cfg, num, cat)
    preprocessor = template.named_steps["prep"]
    if model == "catboost":
        preprocessing = {"steps": [type(preprocessor).__name__], "numeric": "passthrough",
                         "categorical": "CatBoost native", "cat_features": list(cat)}
    else:
        transformers = dict((name, transform) for name, transform, _ in
                            preprocessor.named_steps["transform"].transformers)
        encoder = transformers["cat"]
        preprocessing = {
            "steps": [type(step).__name__ for step in preprocessor.named_steps.values()],
            "numeric": transformers["num"],
            "categorical": type(encoder).__name__,
            "encoder": {key: encoder.get_params()[key] for key in ("drop", "handle_unknown", "sparse_output")},
            "categories": {name: CATEGORY_LEVELS[name] for name in cat},
            "remainder": preprocessor.named_steps["transform"].remainder,
        }
    return {
        "model": model, "numeric_inputs": num, "categorical_inputs": cat,
        "pipeline_steps": {key: type(step).__name__ for key, step in template.named_steps.items()},
        "preprocessing": preprocessing, "clip_negative": template.clip_negative,
        "fe_config": cfg.to_dict(),
        "baseline_params": effective_model_params(model, cfg.model.params, cfg.random_state),
        "spaces": {"cpu": space_for(model, "cpu"),
                   **({"gpu": space_for(model, "cuda")} if model != "random_forest" else {})},
    }


def completed_search(study):
    return [t for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
            if t.user_attrs["kind"] == "search"]


def run_trial(study, storage, kind, slot, space, evaluate, checkpoint):
    # Reconstruct the sampler from a fixed seed and the logical slot, even after FAIL.
    seed = int(np.random.SeedSequence([SEED, slot]).generate_state(1)[0])
    study = optuna.load_study(
        study_name=study.study_name, storage=storage,
        sampler=TPESampler(seed=seed, n_startup_trials=STARTUP_TRIALS),
        pruner=optuna.pruners.NopPruner(),
    )
    trial = study.ask()
    started = perf_counter()
    try:
        trial.set_user_attr("kind", kind)
        trial.set_user_attr("slot", slot)
        sampled = suggest(trial, space) if kind == "search" else {}
        trial.set_user_attr("model_overrides", sampled)
        checkpoint()
        started = perf_counter()
        folds, effective = evaluate(sampled)
        if len(folds) != 4 or not np.isfinite(folds).all():
            raise ValueError(f"Ожидалось четыре конечных RMSE, получено {folds}")
        trial.set_user_attr("fold_rmse", [float(score) for score in folds])
        trial.set_user_attr("model_params", effective)
        trial.set_user_attr("seconds", perf_counter() - started)
        finished = study.tell(trial, float(np.mean(folds)))
    except (Exception, KeyboardInterrupt):
        trial.set_user_attr("seconds", perf_counter() - started)
        study.tell(trial, state=TrialState.FAIL, skip_if_finished=True)
        checkpoint()
        raise
    checkpoint()
    return finished


def _candidate(cfg, overrides, backend, threads):
    return replace(cfg, model=ModelConfig(
        name=cfg.model.name,
        params={**cfg.model.params, **overrides, **runtime_params(cfg.model.name, backend, threads)},
    ))


def _trial_row(trial):
    attrs = trial.user_attrs
    scores = attrs.get("fold_rmse", [])
    return {
        "trial": trial.number, "slot": attrs.get("slot"), "kind": attrs.get("kind"), "state": trial.state.name,
        "cv_rmse": trial.value, "cv_std": float(np.std(scores)) if scores else None, "fold_rmse": scores,
        "seconds": attrs.get("seconds", trial.duration.total_seconds() if trial.duration else None),
        "params": attrs.get("model_overrides", trial.params), "suggestions": trial.params,
        "model_params": attrs.get("model_params"),
    }


def _importance(search, space):
    def evaluate(group):
        if len(group) < 10 or len({t.value for t in group}) < 2:
            return {}
        names = set.intersection(*(set(trial.distributions) for trial in group))
        common = [
            name for name in sorted(names)
            if all(trial.distributions[name] == group[0].distributions[name] for trial in group)
            and len({trial.params[name] for trial in group}) > 1
        ]
        if not common:
            return {}
        history = optuna.create_study(direction="minimize")
        history.add_trials(group)
        evaluator = optuna.importance.FanovaImportanceEvaluator(seed=SEED, n_trees=32)
        return optuna.importance.get_param_importances(history, evaluator=evaluator, params=common)

    conditional = {}
    for spec in space.values():
        if condition := spec.get("when"):
            key, value = condition
            group = [trial for trial in search if trial.params.get(key) == value]
            if result := evaluate(group):
                conditional[f"{key} = {value}"] = result
    return {"global": evaluate(search), "conditional": conditional}


def _export(folder, cfg, manifest, environment, probe, study, fit_and_score):
    trials = [_trial_row(t) for t in study.get_trials(deepcopy=False)]
    finished = [row for row in trials if row["state"] == "COMPLETE"]
    search = sorted((row for row in finished if row["kind"] == "search"), key=lambda row: row["cv_rmse"])
    baseline = next((row for row in finished if row["kind"] == "baseline"), None)
    best = min(finished, key=lambda row: (row["cv_rmse"], row["trial"]))
    portable = _candidate(cfg, best["params"], "cpu", manifest["threads"])
    portable = replace(portable, data_path=None, tuning=TuningConfig(), evaluate_test=False)

    with NamedTemporaryFile(dir=folder, mode="w", encoding="utf-8", newline="", delete=False) as handle:
        temp = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=trials[0].keys())
        writer.writeheader()
        writer.writerows({k: _json(v) if isinstance(v, (list, dict)) else v for k, v in row.items()} for row in trials)
    temp.replace(folder / "trials.csv")
    _write_json(folder / "pipeline_config.json", portable.to_dict())
    _write_json(folder / "best_params.json", {
        "selected": best, "best_search": search[0] if search else None,
        "boundary_hits": boundary_hits(search[0]["params"], manifest["space"]) if search else {},
    })

    selected_scores = fit_and_score(best)
    comparison = {"selected": selected_scores}
    if baseline:
        comparison["baseline"] = selected_scores if baseline == best else fit_and_score(baseline)
    report = {
        "model": cfg.model.name, "manifest": manifest, "environment": environment, "device_probe": probe,
        "counts": dict(Counter(row["state"] for row in trials)),
        "completed_search": len(search),
        "unique_configurations": len({_json(row["model_params"]) for row in finished}),
        "unique_search_configurations": len({_json(row["params"]) for row in search}),
        "trial_seconds": sum(row["seconds"] or 0 for row in trials),
        "best": best, "baseline": baseline, "top_10": search[:10],
        "best_search_boundary_hits": boundary_hits(search[0]["params"], manifest["space"]) if search else {},
        "importance": _importance(completed_search(study), manifest["space"]), "comparison": comparison,
    }
    _write_json(folder / "report.json", report)
    return report


def _backend_for(cfg, num, cat, X, y, cv, args, data_digest, code, environment):
    model = cfg.model.name
    device = args.device
    hardware = hardware_signature(device != "cpu" and model != "random_forest")
    signature = {
        "protocol": 1, "model": model, "code": code, "dataset_sha256": data_digest,
        "config": replace(cfg, data_path=None).to_dict(), "threads": args.threads,
        "environment": {key: environment[key] for key in ("python", "packages", "machine")},
        "hardware": hardware,
    }
    fingerprint = sha256(_json(signature).encode()).hexdigest()[:16]
    mode = "cpu" if device == "cpu" else "comparison"
    path = args.benchmark_dir / f"{model}-{mode}-{fingerprint}.json"
    measuring = args.benchmark or args.benchmark_before_tuning
    record = None
    if measuring or device != "auto" or model == "random_forest":
        backend, probe = choose_backend(cfg, num, cat, X, y, device, args.threads, nvidia=hardware["gpu"])
        if measuring:
            if args.verbose:
                print(f"{model}: benchmark на {'CPU' if backend == 'cpu' else f'CPU и {backend}'} · "
                      f"{args.threads} поток(а) · один фолд Train", flush=True)
            results = benchmark(cfg, num, cat, X, y, cv, backend, args.threads)
            record = {
                "model": model, "device": probe, "results": results, "threads": args.threads,
                "dataset_sha256": data_digest, "code": code, "compatibility": signature,
                "tested_backend": backend,
            }
            _write_json(path, record)
    if device == "auto" and model != "random_forest":
        if record is None and path.is_file():
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                record = None
        backend = benchmark_winner(record, signature)
        if backend is None:
            raise ValueError(f"{model}: DEVICE=auto требует совместимого benchmark. "
                             "Запустите --benchmark --device auto либо добавьте --benchmark-before-tuning.")
        probe = {**record["device"], "requested": "auto",
                 "reason": "Минимальное время совместимого benchmark", "benchmark": str(path),
                 "seconds": {key: value["seconds"] for key, value in record["results"].items()}}
    return backend, probe, record


def _study_path(profile, model, backend, space, smoke):
    relative = Path(profile) / model / backend
    if space != space_for(model, backend, smoke):
        relative /= "space-" + sha256(_json(space).encode()).hexdigest()[:16]
    return relative


class StudyLog:
    """Streams the worker log and attaches its startup lines to the resolved study."""

    def __init__(self, stack):
        self.stack = stack
        self.pending = []
        self.file = None

    def stream(self, target):
        log = self

        class Tee:
            def write(self, text):
                if log.file is None:
                    log.pending.append(text)
                else:
                    log.file.write(text)
                return target.write(text)

            def flush(self):
                target.flush()
                if log.file is not None:
                    log.file.flush()

        return Tee()

    def attach(self, folder):
        self.file = self.stack.enter_context((folder / "run.log").open("a", encoding="utf-8", buffering=1))
        self.file.write("\n--- запуск ---\n")
        self.file.writelines(self.pending)
        self.pending.clear()



def _progress(args, ordinal, label, trials):
    def log(message, level=1):
        if args.verbose >= level:
            print(f"[{ordinal} · {label}] {message}", flush=True)

    def update(finished, complete, initial, best, elapsed, checkpoint_status):
        duration = finished.user_attrs["seconds"]
        eta = (trials - complete) * elapsed / max(1, complete - initial)
        kind = "baseline" if finished.user_attrs["kind"] == "baseline" else f"trial {finished.number}"
        log(f"{complete}/{trials} · {kind} RMSE {finished.value:.3f} · лучший {best:.3f} · "
            f"{duration:.1f} с · ETA {eta / 60:.1f} мин · {checkpoint_status}")
        log(f"Фолды: {finished.user_attrs['fold_rmse']} · параметры: "
            f"{_json(finished.user_attrs['model_overrides'])}", 2)

    return log, update


def optimize_model(cfg, raw, *, args, overrides, ordinal, code, environment, resolved=None, execution_log=None):
    threads, trials, smoke = args.threads, args.trials, args.smoke
    num, cat = _input_columns(cfg)
    cols = num + cat
    train, _ = tuning_partition(raw, cfg.split)
    X, y = _model_inputs(cfg, train, cols)
    cv = make_time_series_cv(cfg.split)
    model = cfg.model.name
    profile = "smoke" if smoke else "full"
    base_cfg = replace(cfg, data_path=None)
    data_digest = raw.attrs["dataset"]["sha256"]
    if args.verbose:
        print(f"[{ordinal} · {model}] Запрошено {args.device} · {threads} поток(а) · {profile}", flush=True)
    backend, probe, record = resolved or _backend_for(
        cfg, num, cat, X, y, cv, args, data_digest, code, environment
    )
    if args.expected_backend and backend != args.expected_backend:
        raise ValueError(f"{model}: для продолжения нужен backend {args.expected_backend}, доступен {backend}")
    log, update = _progress(args, ordinal, f"{model}/{backend}", trials)
    log(f"{threads} поток(а) · {probe.get('reason', 'backend проверен')}")
    if durations := probe.get("seconds"):
        log("Замер: " + ", ".join(f"{key} {value:.2f} с" for key, value in durations.items()))
    if backend == "cpu" and probe.get("attempts"):
        log("GPU недоступен. Причины проверки приведены при VERBOSE=2.")
    log(f"Устройство и benchmark: {_json(probe)}", 2)
    if record is not None and (args.benchmark or args.benchmark_before_tuning):
        relative = Path(profile) / model / backend
        benchmark_file = args.output / relative / "benchmark.json"
        _write_json(benchmark_file, record)
        if args.benchmark and execution_log is not None:
            execution_log.attach(benchmark_file.parent)
        print(f"[{ordinal} · {model}] Benchmark: "
              + ", ".join(f"{key} {item['seconds']:.2f} с" for key, item in record["results"].items())
              + f" · выбран {backend}", flush=True)
        if args.benchmark:
            return relative

    space = effective_space(model, backend, smoke, overrides)
    relative = _study_path(profile, model, backend, space, smoke)
    folder = args.output / relative
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": 1, "code": code, "dataset_id": cfg.dataset,
        "dataset_sha256": raw.attrs["dataset"]["sha256"], "base_config": base_cfg.to_dict(),
        "feature_columns": cols, "space": space, "profile": profile, "backend": backend,
        "threads": threads, "seed": SEED, "startup_trials": STARTUP_TRIALS,
        "environment": {key: environment[key] for key in ("python", "packages", "machine", "sqlite")},
        "gpu": probe.get("nvidia") if backend != "cpu" else None,
        "train": _time_range(train),
        "folds": [{"train": _time_range(train.iloc[i]), "validation": _time_range(train.iloc[j])}
                  for i, j in cv.split(X)],
    }
    stg = args.work / relative
    database = stg / "study.sqlite3"
    snapshots = args.backup / relative / "snapshots" if args.backup is not None else None
    checkpoint_status = "checkpoint сохранён" if snapshots is not None else "SQLite локально"

    def checkpoint():
        if snapshots is not None:
            snapshot(database, snapshots)
            log(f"Checkpoint: {snapshots}", 2)

    def evaluate(overrides):
        candidate = _candidate(cfg, overrides, backend, threads)
        pipeline = _configured_pipeline(candidate, num, cat)
        return cross_validate(pipeline, X, y, cv), effective_model_params(model, candidate.model.params, cfg.random_state)

    with study_lock(stg):
        restore(database, snapshots, log=log)
        study, storage = open_study(database, model, manifest, log=log)
        try:
            if execution_log is not None:
                execution_log.attach(folder)
            complete = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
            initial = len(completed_search(study))
            log(f"Завершено {initial}/{trials} поисковых trials · {folder}")
            best = min((trial.value for trial in complete), default=float("inf"))
            if not smoke and not any(t.user_attrs["kind"] == "baseline" for t in complete):
                finished = run_trial(study, storage, "baseline", 0, space, evaluate, checkpoint)
                best = finished.value
                log(f"Baseline RMSE {best:.3f} · {finished.user_attrs['seconds']:.1f} с · {checkpoint_status}")
                log(f"Фолды baseline: {finished.user_attrs['fold_rmse']}", 2)
            started = perf_counter()
            for slot in range(initial, trials):
                finished = run_trial(study, storage, "search", slot, space, evaluate, checkpoint)
                best = min(best, finished.value)
                update(finished, slot + 1, initial, best, perf_counter() - started, checkpoint_status)

            # The external Validation frame is prepared only after CV selects the winner.
            validation, all_validation = tuning_partition(raw, cfg.split, validation=True)
            X_val, y_val = _model_inputs(cfg, validation, cols)

            def fit_and_score(row):
                candidate = _candidate(cfg, row["params"], backend, threads)
                pipeline = _configured_pipeline(candidate, num, cat)
                started = perf_counter()
                pipeline.fit(X, y)
                fit_seconds = perf_counter() - started
                metrics, predictions = _model_metrics(pipeline, X, y, X_val, y_val, row["fold_rmse"])
                metrics["fit_seconds"] = fit_seconds
                if cfg.evaluate_all_hours:
                    metrics["all_hours_validation"] = _evaluate_all_hours(all_validation, predictions, cfg.target)
                return metrics

            report = _export(folder, cfg, manifest, environment, probe, study, fit_and_score)
            print(f"[{ordinal} · {model}/{backend}] {report['completed_search']}/{trials} · "
                  f"CV RMSE {report['best']['cv_rmse']:.3f} · "
                  f"Validation RMSE {report['comparison']['selected']['val_metrics']['RMSE']:.3f} · {folder}", flush=True)
        finally:
            storage.remove_session()
            storage.engine.dispose()
    return relative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*MODELS, "all"), default="all")
    parser.add_argument("--trials", type=int, default=50, help="Целевое число COMPLETE поисковых trials")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "auto", "gpu"), default="cpu")
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--expected-backend", choices=("cpu", "cuda", "opencl"), help="Проверить backend возобновляемого study")
    parser.add_argument("--verbose", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--spaces", type=Path, help="JSON переопределений диапазонов по моделям")
    parser.add_argument("--benchmark-dir", type=Path, help="Каталог совместимых замеров для DEVICE=auto")
    parser.add_argument("--work", type=Path, default=ROOT / "runs/optuna/work")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/optuna/results")
    parser.add_argument("--backup", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--benchmark", action="store_true")
    modes.add_argument("--describe", action="store_true")
    modes.add_argument("--benchmark-before-tuning", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.expected_backend and args.model == "all":
        parser.error("--expected-backend применяется к одной модели")
    if args.threads < 1 or args.trials < 1:
        parser.error("--threads и --trials должны быть положительными")
    if args.smoke and (args.trials > 3 or args.threads > 2 or args.device != "cpu"):
        parser.error("--smoke требует CPU, не более 2 потоков и не более 3 trials")
    if args.smoke and args.spaces is not None:
        parser.error("--smoke использует фиксированное уменьшенное пространство")
    args.benchmark_dir = args.benchmark_dir or args.output / "benchmarks"
    reference = (ROOT / "results/reference/optuna").resolve()
    for path in (args.output, args.work, args.backup, args.benchmark_dir):
        if path is not None and path.resolve().is_relative_to(reference):
            parser.error("Эталонный снимок используется только для чтения")
    try:
        overrides = normalize_spaces(json.loads(args.spaces.read_text(encoding="utf-8"))) if args.spaces else {}
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    optuna.logging.set_verbosity(logging.WARNING)
    models = MODELS if args.model == "all" else (args.model,)
    if args.describe:
        _write_json(args.output / "setup.json", {model: describe(model) for model in models})
        return
    if args.work.resolve().is_relative_to("/content/drive"):
        parser.error("--work должен находиться на локальном диске Colab")
    configs = [_config(model, args.data_path) for model in models]
    with threadpool_limits(limits=args.threads):
        raw = dataset_with_digest(configs[0])
        for cfg in configs:
            if (cfg.dataset, cfg.data_path, cfg.target) != (configs[0].dataset, configs[0].data_path, configs[0].target):
                raise ValueError("Исходные FE-конфигурации используют разные данные")
        code = _code_version()
        environments = {cfg.model.name: _environment(cfg.model.name) for cfg in configs}
        resolved = {}
        if args.device == "auto" and not (args.benchmark or args.benchmark_before_tuning):
            # Validate the cache for every requested booster before any study runs.
            for cfg in configs:
                model = cfg.model.name
                if model != "random_forest":
                    try:
                        resolved[model] = _backend_for(
                            cfg, None, None, None, None, None, args,
                            raw.attrs["dataset"]["sha256"], code, environments[model],
                        )
                    except ValueError as exc:
                        parser.exit(2, f"{exc}\n")
        runs = []
        for number, cfg in enumerate(configs, 1):
            model = cfg.model.name
            with ExitStack() as stack:
                log = None
                if args.verbose == 2:
                    log = StudyLog(stack)
                    stack.enter_context(redirect_stdout(log.stream(sys.stdout)))
                    stack.enter_context(redirect_stderr(log.stream(sys.stderr)))
                    # Optuna's default handler may have captured stderr at import time.
                    handler = logging.StreamHandler(sys.stderr)
                    logger = optuna.logging.get_logger("optuna")
                    optuna.logging.disable_default_handler()
                    logger.addHandler(handler)
                    stack.callback(optuna.logging.enable_default_handler)
                    stack.callback(logger.removeHandler, handler)
                try:
                    relative = optimize_model(
                        cfg, raw, args=args, overrides=overrides, ordinal=f"{number}/{len(configs)}",
                        code=code, environment=environments[model], resolved=resolved.get(model),
                        execution_log=log,
                    )
                except BaseException:
                    if log is not None and log.file is not None:
                        traceback.print_exc(file=log.file)
                    raise
            runs.append(relative.as_posix())
        _write_json(args.output / ("benchmark_index.json" if args.benchmark else "run_index.json"), runs)


if __name__ == "__main__":
    main()
