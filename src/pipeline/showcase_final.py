"""Compare the fixed ensembles, freeze the winner and evaluate it separately."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from warnings import catch_warnings, filterwarnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .config import PipelineConfig, config_from_file
from .data import add_features, feature_groups, load_dataset
from .importance import correlation_groups, permutation_importance
from .importance_experiment import MIN_ASSOCIATION, REPEATS, SEED, semantic_groups
from .models import build_pipeline, effective_model_params
from .showcase_individual import (
    THREADS, fit_timed, predict, read_json, require, time_range, write_json,
)
from .validation import clip_predictions, make_time_series_cv, regression_metrics, working_hours_mask


BASES = ("catboost_base", "lightgbm_base", "xgboost_base", "random_forest_optuna")
MEAN, STACKING = "mean", "stacking"
ALPHA = 1.0
TOLERANCE = 1e-10


def pipeline_for(cfg, frame):
    numeric, categorical = feature_groups(cfg.features, target=cfg.target)
    inputs = add_features(frame, cfg.features)[numeric + categorical]
    require(inputs.index.equals(frame.index), "Feature generation changed row identity")
    pipeline = build_pipeline(
        cfg.model.name, cfg.model.params, numeric, categorical, cfg.random_state,
        clip_negative=cfg.clip_negative, numeric_scaler=cfg.numeric_scaler,
    )
    return pipeline, inputs


def feature_inputs(cfg, frame, columns):
    inputs = add_features(frame, cfg.features)[columns]
    require(inputs.index.equals(frame.index), "Feature generation changed row identity")
    return inputs


def scores(target, predictions):
    require(target.index.equals(predictions.index), "Prediction and target indices differ")
    return regression_metrics(target, predictions, clip_negative=False)


def fold_info(frame, folds, gap):
    info = []
    for number, (fit, check) in enumerate(folds, 1):
        require(check[0] - fit[-1] - 1 == gap, "Unexpected CV gap")
        previous, following = frame.iloc[fit], frame.iloc[check]
        end, start = previous["timestamp"].iloc[-1], following["timestamp"].iloc[0]
        require(end < start and not np.intersect1d(fit, check).size, "Temporal leakage in a CV fold")
        info.append({
            "fold": number, "train": time_range(previous), "validation": time_range(following),
            "gap_rows": gap, "gap_hours": (start - end).total_seconds() / 3600 - 1,
        })
    return info


def check_positions(folds):
    positions = np.concatenate([check for _, check in folds])
    require(np.all(np.diff(positions) > 0), "CV check windows overlap or are out of order")
    return positions


def build_oof(pipelines, inputs, target, folds):
    """Reuses the manual chronological OOF approach of notebook 03, §5."""
    pred = pd.DataFrame(index=target.index, columns=BASES, dtype=float)
    elapsed = 0.0
    for fit, check in folds:
        for key in BASES:
            x = inputs[key]
            require(x.index.equals(target.index), f"{key}: OOF rows differ")
            model, seconds = fit_timed(pipelines[key], x.iloc[fit], target.iloc[fit])
            pred.loc[x.index[check], key] = predict(model, x.iloc[check])
            elapsed += seconds
    return pred.dropna(), elapsed


def fit_meta(predictions, target, folds):
    expected = target.index[check_positions(folds)]
    require(predictions.index.equals(expected) and tuple(predictions) == BASES
            and np.isfinite(predictions.to_numpy()).all(), "Incomplete or misaligned stacking OOF")
    meta = Ridge(alpha=ALPHA)
    start = perf_counter()
    meta.fit(predictions, target.loc[expected])
    return meta, perf_counter() - start


def combine(base_predictions, meta=None):
    require(tuple(base_predictions) == BASES, "Unexpected ensemble column order")
    values = base_predictions.mean(axis=1) if meta is None else meta.predict(base_predictions)
    return pd.Series(clip_predictions(values, True), index=base_predictions.index)


def saved_development(csv, directory):
    report = read_json(directory / "report.json")
    cfgs = {key: config_from_file(directory / "configs" / f"{key}.json") for key in report["candidates"]}
    control = cfgs[BASES[0]]
    n_train = report["partitions"]["train"]["all_hours"]["rows"]
    n_val = report["partitions"]["validation"]["all_hours"]["rows"]
    # Parse only the confirmed chronological prefix of the pinned CSV before the lock.
    prefix = load_dataset(csv, control.dataset, target=control.target, row_limit=n_train + n_val)
    require(prefix.attrs["dataset"]["sha256"] == report["dataset_sha256"], "Unexpected CSV digest")
    train_raw, val_raw = prefix.iloc[:n_train], prefix.iloc[n_train:]
    train, val = (frame.loc[working_hours_mask(frame)] for frame in (train_raw, val_raw))
    folds = list(make_time_series_cv(control.split).split(train))
    require(fold_info(train, folds, control.split.cv_gap) == report["folds"], "Cached fold boundaries differ")
    saved = {
        key: pd.read_csv(directory / f"{key}.csv", index_col="row_id", parse_dates=["timestamp"])
        for key in ("train", "validation", "oof")
    }
    oof_positions = check_positions(folds)
    for name, frame in (("train", train), ("validation", val), ("oof", train.iloc[oof_positions])):
        require(saved[name].index.equals(frame.index) and saved[name]["timestamp"].eq(frame["timestamp"]).all()
                and saved[name][control.target].equals(frame[control.target]), f"{name}: cached rows differ")
        matrix = saved[name][list(cfgs)].to_numpy()
        require(np.isfinite(matrix).all() and (matrix >= 0).all(), f"{name}: invalid predictions")
    np.testing.assert_array_equal(saved["oof"]["fold"], np.repeat(
        range(1, len(folds) + 1), [len(check) for _, check in folds],
    ))

    comparison = pd.read_csv(directory / "comparison.csv", index_col="candidate")
    require(set(comparison.index) == set(cfgs) and len(comparison) == 9, "Unexpected candidate list")
    for key, cfg in cfgs.items():
        require(cfg.split == control.split and not cfg.split.keep_non_functioning and cfg.clip_negative
                and cfg.tuning.method == "none" and not cfg.evaluate_test and cfg.target == control.target
                and cfg.dataset == control.dataset, f"{key}: inconsistent development protocol")
        metrics = report["candidates"][key]
        # CSV stores all predictions in double precision, while XGBoost was scored in float32.
        dtype = "float32" if cfg.model.name == "xgboost" else "float64"
        cv = [
            scores(group[control.target], group[key].astype(dtype))["RMSE"]
            for _, group in saved["oof"].groupby("fold")
        ]
        train_scores = scores(saved["train"][control.target], saved["train"][key].astype(dtype))
        val_scores = scores(saved["validation"][control.target], saved["validation"][key].astype(dtype))
        np.testing.assert_allclose(cv, metrics["cv_rmse_folds"], rtol=0, atol=TOLERANCE)
        expected = {
            "inputs": len(metrics["feature_columns"]), "cv_rmse_mean": float(np.mean(cv)),
            "cv_rmse_std": float(np.std(cv)), "train_rmse": train_scores["RMSE"],
            "validation_rmse": val_scores["RMSE"], "validation_mae": val_scores["MAE"],
            "validation_r2": val_scores["R2"], "train_fit_seconds": metrics["fit_seconds"],
            "cv_fit_seconds_total": sum(metrics["cv_fit_seconds"]),
            **{f"cv_F{number}_rmse": score for number, score in enumerate(cv, 1)},
        }
        np.testing.assert_allclose(comparison.loc[key, list(expected)], list(expected.values()), rtol=0, atol=TOLERANCE)
        for split, calculated in (("train_metrics", train_scores), ("val_metrics", val_scores)):
            np.testing.assert_allclose(
                list(calculated.values()), list(metrics[split].values()), rtol=0, atol=TOLERANCE,
            )
    return report, cfgs, train, val, folds, saved, comparison


def compare_ensembles(report, cfgs, train, folds, cached, comparison, output):
    pipelines, inputs = {}, {}
    for key in BASES:
        pipelines[key], inputs[key] = pipeline_for(cfgs[key], train)
    target = train[cfgs[BASES[0]].target]
    outer_info, nested_predictions, stack_folds = [], [], []
    cv_fit = {MEAN: 0.0, STACKING: 0.0}
    for number, (fit, check) in enumerate(folds, 1):
        outer_train = train.iloc[fit]
        cv = cfgs[BASES[0]].split
        inner = list(make_time_series_cv(cv).split(outer_train))
        info = fold_info(outer_train, inner, cv.cv_gap)
        inner_target = target.iloc[fit]
        inner_inputs = {key: inputs[key].iloc[fit] for key in BASES}
        oof, seconds = build_oof(pipelines, inner_inputs, inner_target, inner)
        meta, meta_seconds = fit_meta(oof, inner_target, inner)
        require(train.loc[oof.index, "timestamp"].max() < train["timestamp"].iloc[check[0]]
                and oof.index.intersection(train.index[check]).empty, "Outer check leaked into stacking")
        nested_predictions.append(oof.assign(outer_fold=number))
        outer_base = cached["oof"].loc[train.index[check], list(BASES)]
        stack_folds.append(combine(outer_base, meta))
        base_seconds = sum(report["candidates"][key]["cv_fit_seconds"][number - 1] for key in BASES)
        cv_fit[MEAN] += base_seconds
        cv_fit[STACKING] += base_seconds + seconds + meta_seconds
        outer_info.append({
            "outer_fold": number, "inner_folds": info, "oof_rows": len(oof),
            "inner_fit_seconds": seconds, "meta_fit_seconds": meta_seconds,
        })
    pd.concat(nested_predictions).to_csv(output / "nested_oof.csv", index_label="row_id")

    meta, meta_seconds = fit_meta(cached["oof"][list(BASES)], target, folds)
    joblib.dump(meta, output / "development_meta.joblib")
    shared = sum(comparison.loc[key, "train_fit_seconds"] for key in BASES)
    base_oof_seconds = cv_fit[MEAN]
    fit_seconds = {MEAN: shared, STACKING: shared + base_oof_seconds + meta_seconds}
    union = len({c for key in BASES for c in report["candidates"][key]["feature_columns"]})
    for split, frame in cached.items():
        base = frame[list(BASES)]
        frame[MEAN] = combine(base)
        frame[STACKING] = pd.concat(stack_folds) if split == "oof" else combine(base, meta)
        frame[["timestamp", target.name, *BASES, MEAN, STACKING]
              + (["fold"] if split == "oof" else [])].to_csv(output / f"{split}.csv", index_label="row_id")

    for key in (MEAN, STACKING):
        cv_scores = [scores(group[target.name], group[key])["RMSE"] for _, group in cached["oof"].groupby("fold")]
        val_metrics = scores(cached["validation"][target.name], cached["validation"][key])
        comparison.loc[key] = {
            "inputs": union, "cv_rmse_mean": float(np.mean(cv_scores)), "cv_rmse_std": float(np.std(cv_scores)),
            "train_rmse": scores(target, cached["train"][key])["RMSE"],
            "validation_rmse": val_metrics["RMSE"], "validation_mae": val_metrics["MAE"],
            "validation_r2": val_metrics["R2"], "train_fit_seconds": fit_seconds[key],
            "cv_fit_seconds_total": cv_fit[key],
            **{f"cv_F{number}_rmse": score for number, score in enumerate(cv_scores, 1)},
        }
    correlations = {
        split: frame[list(BASES)].rsub(frame[target.name], axis=0).corr().to_dict()
        for split, frame in cached.items() if split in ("oof", "validation")
    }
    return {
        "bases": list(BASES), "mean_weights": dict.fromkeys(BASES, 1 / len(BASES)),
        "alpha": ALPHA, "meta_coefficients": dict(zip(BASES, meta.coef_.tolist(), strict=True)),
        "meta_intercept": float(meta.intercept_), "oof_rows": len(cached["oof"]),
        "outer_folds": outer_info, "residual_correlation": correlations,
    }


def built_in(pipeline, numeric, categorical):
    tree = pipeline.named_steps["model"]
    prep = pipeline.named_steps["prep"]
    if hasattr(tree, "get_feature_importance"):
        kind = "PredictionValuesChange"
        values = tree.get_feature_importance(type=kind)
        names = tree.feature_names_
    else:
        if hasattr(tree, "booster_"):
            kind = "gain"
            values = tree.booster_.feature_importance(importance_type=kind)
        else:
            kind = "gain" if hasattr(tree, "get_booster") else "MDI"
            values = tree.feature_importances_
        transform = prep.named_steps["transform"]
        encoder = transform.named_transformers_["cat"]
        names = list(numeric)
        for column, categories in zip(categorical, encoder.categories_, strict=True):
            names.extend([column] * len(categories))
    require(len(names) == len(values), "Built-in feature names differ from the fitted tree")
    weights = pd.Series(values, index=names).groupby(level=0).sum()
    return kind, (100 * weights / weights.sum()).to_dict()


def interpret(key, cfg, train, validation, cached, individual, output):
    bundle = joblib.load(individual / "models" / f"{key}.joblib")
    model, columns = bundle["full"], bundle["columns"]
    numeric, categorical = feature_groups(cfg.features, target=cfg.target)
    require(columns == numeric + categorical, "Interpretation inputs differ from the saved model")
    x_train = feature_inputs(cfg, train, columns)
    x_val = feature_inputs(cfg, validation, columns)
    y = validation[cfg.target]
    np.testing.assert_allclose(predict(model, x_val), cached["validation"][key], rtol=0, atol=TOLERANCE)
    kind, tree_scores = built_in(model, numeric, categorical)
    association, _, clusters = correlation_groups(x_train, categorical, min_association=MIN_ASSOCIATION)
    methods = {
        "PI": {column: (column,) for column in columns},
        "GPI_semantic": semantic_groups(columns),
        "GPI_association": {f"K{i}": group for i, group in enumerate(clusters, 1)},
    }
    baseline, values = permutation_importance(
        model, x_val, y, [group for groups in methods.values() for group in groups.values()],
        repeats=REPEATS, random_state=SEED,
    )
    write_json(output / "importance.json", {
        "candidate": key, "inputs": columns, "baseline_rmse": baseline, "repeats": REPEATS, "seed": SEED,
        "min_association": MIN_ASSOCIATION, "association": association.to_dict(),
        "built_in": {"method": kind, "percent": tree_scores},
        "permutation": {
            method: [{"name": name, "columns": list(group), **values[group]} for name, group in groups.items()]
            for method, groups in methods.items()
        },
    })


def frozen_predict(bundle, frame):
    predictions = {}
    for member, component in bundle["components"].items():
        cfg = PipelineConfig.from_dict(component["config"])
        inputs = feature_inputs(cfg, frame, component["columns"])
        predictions[member] = predict(component["pipeline"], inputs)
    if bundle["winner"] in (MEAN, STACKING):
        return combine(pd.DataFrame(predictions), bundle["meta"])
    return predictions[bundle["winner"]]


def lock_and_refit(winner, comparison, report, cfgs, train, validation, output):
    members = BASES if winner in (MEAN, STACKING) else (winner,)
    control = cfgs[members[0]]
    development = pd.concat([train, validation])
    require(development.index.is_unique and development["timestamp"].is_monotonic_increasing,
            "Refit development rows are out of order")
    selection = {
        "winner": winner, "selection_metric": "validation_rmse",
        "validation_rmse": float(comparison.loc[winner, "validation_rmse"]),
        "dataset": control.dataset, "dataset_sha256": report["dataset_sha256"], "target": control.target,
        "split": report["split"], "clip_negative": True,
        "first_test_row": sum(v["all_hours"]["rows"] for v in report["partitions"].values()),
        "development": time_range(development), "threads_per_model": THREADS,
        "members": [{
            "id": key, "config": cfgs[key].to_dict(), "seed": cfgs[key].random_state,
            "columns": report["candidates"][key]["feature_columns"],
            "effective_model_params": effective_model_params(
                cfgs[key].model.name, cfgs[key].model.params, cfgs[key].random_state,
            ),
        } for key in members],
        "mean_weights": dict.fromkeys(members, 1 / len(members)) if winner == MEAN else None,
        "stacking_alpha": ALPHA if winner == STACKING else None,
        "population": "working hours", "training": "Train + Validation",
    }
    selection_path = output / "selection.json"
    write_json(selection_path, selection)
    lock_digest = sha256(selection_path.read_bytes()).hexdigest()

    pipelines, inputs, components = {}, {}, {}
    for spec in selection["members"]:
        key = spec["id"]
        pipelines[key], inputs[key] = pipeline_for(cfgs[key], development)
    target = development[control.target]
    meta = None
    details = {}
    if winner == STACKING:
        folds = list(make_time_series_cv(control.split).split(development))
        details["folds"] = fold_info(development, folds, control.split.cv_gap)
        oof, _ = build_oof(pipelines, inputs, target, folds)
        meta, _ = fit_meta(oof, target, folds)
        details["oof_rows"] = len(oof)
        oof.to_csv(output / "refit_oof.csv", index_label="row_id")
    fit_times = {}
    for spec in selection["members"]:
        key = spec["id"]
        fitted, fit_times[key] = fit_timed(pipelines[key], inputs[key], target)
        components[key] = {"pipeline": fitted, "config": spec["config"], "columns": spec["columns"]}

    bundle_path = output / "winner.joblib"
    bundle = {"winner": winner, "lock_sha256": lock_digest, "components": components, "meta": meta}
    joblib.dump(bundle, bundle_path, compress=3)
    restored = joblib.load(bundle_path)
    before, after = frozen_predict(bundle, validation), frozen_predict(restored, validation)
    np.testing.assert_array_equal(before.to_numpy(), after.to_numpy())
    write_json(output / "refit.json", {
        **details, "lock_sha256": lock_digest, "model_sha256": sha256(bundle_path.read_bytes()).hexdigest(),
        "train_fit_seconds": fit_times, "reload_checked_rows": len(validation),
        "reload_max_abs_difference": float(np.max(np.abs(before - after))),
    })


def develop(csv, individual, output):
    report, cfgs, train, val, folds, cached, comparison = saved_development(csv, individual)
    output.mkdir(parents=True, exist_ok=False)
    diagnostics = compare_ensembles(report, cfgs, train, folds, cached, comparison, output)
    comparison = comparison.sort_values("validation_rmse", kind="stable")
    comparison["inputs"] = comparison["inputs"].astype(int)
    comparison.to_csv(output / "comparison.csv", index_label="candidate")
    winner = comparison.index[0]
    tree = next(key for key in comparison.index if key in cfgs and cfgs[key].model.name != "ridge")
    interpret(tree, cfgs[tree], train, val, cached, individual, output)
    write_json(output / "development.json", {
        "individual_source": str(individual), "individual_count_verified": len(cfgs),
        "dataset_sha256": report["dataset_sha256"], "folds": report["folds"],
        "working_partitions": {k: time_range(v) for k, v in (("train", train), ("validation", val))},
        "winner": winner, "importance_candidate": tree, **diagnostics,
    })
    lock_and_refit(winner, comparison, report, cfgs, train, val, output)
    print(f"Locked and refitted {winner}: Validation RMSE {comparison.iloc[0]['validation_rmse']:.6f}", flush=True)


def evaluate_test(csv, output):
    test_dir = output / "test"
    require(not test_dir.exists(), "Test has already been opened for this run")
    selection_path = output / "selection.json"
    selection = read_json(selection_path)
    refit = read_json(output / "refit.json")
    bundle_path = output / "winner.joblib"
    require(sha256(selection_path.read_bytes()).hexdigest() == refit["lock_sha256"]
            and sha256(bundle_path.read_bytes()).hexdigest() == refit["model_sha256"],
            "Selection or refitted model differs from its frozen artifact")
    bundle = joblib.load(bundle_path)
    require(bundle["lock_sha256"] == refit["lock_sha256"] and bundle["winner"] == selection["winner"],
            "Loaded model differs from the frozen selection")
    test_dir.mkdir()
    raw = load_dataset(csv, selection["dataset"], target=selection["target"])
    require(raw.attrs["dataset"]["sha256"] == selection["dataset_sha256"], "Unexpected CSV digest")
    test_raw = raw.iloc[selection["first_test_row"]:]
    test = test_raw.loc[working_hours_mask(test_raw)]
    require(test["timestamp"].iloc[0].isoformat() > selection["development"]["end"],
            "Test overlaps with refit data")
    predictions = frozen_predict(bundle, test)
    observed = test[["timestamp", "hour", selection["target"]]].rename(columns={selection["target"]: "actual"})
    observed["prediction"] = predictions
    observed["residual"] = observed["actual"] - observed["prediction"]
    observed["absolute_error"] = observed["residual"].abs()
    observed.to_csv(test_dir / "predictions.csv", index_label="row_id")
    hourly = observed.groupby("hour").agg(
        rows=("actual", "size"), mae=("absolute_error", "mean"), mean_residual=("residual", "mean"),
    )
    hourly.to_csv(test_dir / "hourly.csv")
    metrics = scores(observed["actual"], predictions)
    write_json(test_dir / "report.json", {
        "winner": selection["winner"], "lock_sha256": refit["lock_sha256"], "model_sha256": refit["model_sha256"],
        "all_hours": time_range(test_raw), "working_hours": time_range(test), "metrics": metrics,
        "mean_residual": float(observed["residual"].mean()),
        "assessment": "retrospective: the same historical Test period was evaluated in earlier Showcase revisions",
    })
    print(", ".join(f"{key}={value:.6f}" for key, value in metrics.items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop", "test"))
    parser.add_argument("--data-path", help="Path to the pinned CSV instead of KaggleHub")
    parser.add_argument("--individual", type=Path, default=Path("runs/showcase_individual"))
    parser.add_argument("--output", type=Path, default=Path("runs/showcase_final"))
    args = parser.parse_args()
    with threadpool_limits(limits=THREADS), catch_warnings():
        filterwarnings(
            "ignore", message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
            category=UserWarning,
        )
        if args.stage == "develop":
            develop(args.data_path, args.individual, args.output)
        else:
            evaluate_test(args.data_path, args.output)


if __name__ == "__main__":
    main()
