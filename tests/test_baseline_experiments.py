import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from src.pipeline import (
    ModelConfig,
    PipelineConfig,
    SplitConfig,
    TuningConfig,
    add_features,
    build_pipeline,
    config_from_file,
)
from src.pipeline.tuning import build_search
from src.pipeline.validation import cross_validate, make_time_series_cv, regression_metrics

pipeline_run = importlib.import_module("src.pipeline.run")
CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize(("strategy", "statistic"), [(None, np.mean), ("median", np.median)])
def test_dummy_uses_only_fold_training_targets(strategy, statistic):
    X = pd.DataFrame(index=range(160))
    y = pd.Series(np.arange(len(X), dtype=float) ** 2)
    cv = make_time_series_cv(SplitConfig())
    params = {} if strategy is None else {"strategy": strategy}
    pipeline = build_pipeline("dummy", params, clip_negative=True)

    assert pipeline.named_steps["prep"] == "passthrough"
    expected_rmse = [
        regression_metrics(y.iloc[val_idx], np.full(len(val_idx), statistic(y.iloc[train_idx])))["RMSE"]
        for train_idx, val_idx in cv.split(X)
    ]
    np.testing.assert_allclose(cross_validate(pipeline, X, y, cv), expected_rmse)
    assert not hasattr(pipeline.named_steps["model"], "constant_")
    pipeline.fit(X, y)
    np.testing.assert_allclose(pipeline.predict(X.iloc[:2]), statistic(y))
    pipeline.fit(X, -y)
    np.testing.assert_array_equal(pipeline.predict(X.iloc[:2]), [0, 0])


def test_run_dummy_skips_feature_engineering(monkeypatch, hourly_data):
    frame = hourly_data.assign(rented_bike_count=np.arange(len(hourly_data)) ** 2)
    frame.attrs["dataset"] = {"source": "fixture", "path": "fixture.csv"}
    monkeypatch.setattr(pipeline_run, "load_dataset", lambda *args, **kwargs: frame)

    def reject_feature_engineering(*args, **kwargs):
        pytest.fail("Dummy не использует признаки")

    monkeypatch.setattr(pipeline_run, "add_features", reject_feature_engineering)
    cfg = PipelineConfig(
        model=ModelConfig("dummy", {"strategy": "median"}), split=SplitConfig(cv_gap=2)
    )
    result = pipeline_run.run(cfg)
    assert result["metadata"]["feature_columns"] == []
    assert result["metadata"]["config"]["model"]["params"] == {"strategy": "median"}
    assert len(result["cv_rmse_folds"]) == 4
    assert "test_metrics" not in result


@pytest.mark.parametrize(
    ("name", "scaler_class"),
    [("standard", StandardScaler), ("minmax", MinMaxScaler), ("robust", RobustScaler), ("none", None)],
)
def test_scaler_changes_only_numeric_branch(name, scaler_class):
    train = pd.DataFrame({"temperature": [0.0, 2.0, 3.0, 10.0], "seasons": ["Winter"] * 4})
    val = pd.DataFrame({"temperature": [100.0], "seasons": ["Spring"]})
    y = pd.Series([2.0, 3.0, 6.0, 9.0])
    control = build_pipeline("ridge", {}, ["temperature"], ["seasons"]).fit(train, y)
    cfg = PipelineConfig.from_dict({"model": {"name": "ridge"}, "numeric_scaler": name})
    variant = build_pipeline(
        cfg.model.name, cfg.model.params, ["temperature"], ["seasons"], numeric_scaler=cfg.numeric_scaler
    ).fit(train, y)
    control_prep = control.named_steps["prep"]
    variant_prep = variant.named_steps["prep"]
    transform = variant_prep.named_steps["transform"]
    numeric = transform.named_transformers_["num"]
    if scaler_class is None:
        assert transform.transformers[0][1] == "passthrough"
        expected_numeric = val[["temperature"]].to_numpy()
    else:
        assert isinstance(numeric, scaler_class)
        expected_numeric = scaler_class().fit(train[["temperature"]]).transform(val[["temperature"]])

    np.testing.assert_array_equal(variant_prep.get_feature_names_out(), control_prep.get_feature_names_out())
    transformed = variant_prep.transform(val)
    np.testing.assert_allclose(transformed[:, :1], expected_numeric)
    np.testing.assert_array_equal(transformed[:, 1:], control_prep.transform(val)[:, 1:])
    if name == "standard":
        np.testing.assert_array_equal(variant.predict(val), control.predict(val))


@pytest.mark.parametrize("value", ["unknown", "", 1, []])
def test_rejects_invalid_scaler(value):
    with pytest.raises(ValueError, match="Недопустимый numeric_scaler"):
        build_pipeline("ridge", numeric_scaler=value)


@pytest.mark.parametrize("model", ["dummy", "random_forest", "xgboost", "lightgbm", "catboost"])
def test_rejects_scaler_for_nonlinear_models(model):
    with pytest.raises(ValueError, match="только для линейных моделей"):
        build_pipeline(model, numeric_scaler="none")


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.json")), ids=lambda path: path.stem)
def test_legacy_config_keeps_model_preprocessing(path):
    cfg = config_from_file(path)
    assert cfg.numeric_scaler is None
    pipeline = build_pipeline(cfg.model.name, cfg.model.params, ["temperature"], ["seasons"])
    prep = pipeline.named_steps["prep"]
    if cfg.model.name == "ridge":
        assert isinstance(prep.named_steps["transform"].transformers[0][1], StandardScaler)
    else:
        assert pipeline.named_steps["model"].get_params()["cat_features"] == ("seasons",)


def test_run_passes_scaler_to_grid_search(monkeypatch, hourly_data):
    frame = hourly_data
    frame.attrs["dataset"] = {"source": "fixture", "path": "fixture.csv"}
    monkeypatch.setattr(pipeline_run, "load_dataset", lambda *args, **kwargs: frame)

    def serial_search(*args, **kwargs):
        return build_search(*args, **kwargs).set_params(n_jobs=1)

    def inspect_fit(pipeline, X, y, predictions):
        prep = pipeline.named_steps["prep"].named_steps["transform"]
        numeric = prep.named_transformers_["num"]
        assert isinstance(numeric, MinMaxScaler)
        return {"train_rows_seen": int(numeric.n_samples_seen_)}

    monkeypatch.setattr(pipeline_run, "build_search", serial_search)
    cfg = PipelineConfig(
        model=ModelConfig("ridge"),
        split=SplitConfig(cv_gap=2),
        tuning=TuningConfig(method="grid", param_distributions={"model__alpha": [0.1, 1.0, 10.0]}),
        numeric_scaler="minmax",
    )
    result = pipeline_run.run(cfg, validation_analysis=inspect_fit)
    assert result["metadata"]["config"]["numeric_scaler"] == "minmax"
    assert result["validation_analysis"]["train_rows_seen"] == result["metadata"]["splits"]["train"]["rows"]
    assert result["best_score"] == pytest.approx(-result["cv_rmse_mean"])
    assert result["best_params"]["model__alpha"] in cfg.tuning.param_distributions["model__alpha"]
    assert set(result["metadata"]["feature_columns"]) <= set(add_features(hourly_data, cfg.features))
    assert "test_metrics" not in result
