import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import cross_validate as sklearn_cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

import src.pipeline.run as pipeline_run
from src.pipeline import ModelConfig, PipelineConfig, SplitConfig, build_pipeline
from src.pipeline.config import CATEGORY_LEVELS
from src.pipeline.validation import cross_validate, make_time_series_cv


def test_knn_parameters_and_full_one_hot_encoding():
    X = pd.DataFrame({"temperature": np.arange(12.0), "seasons": ["Winter"] * 12})
    y = -np.arange(12.0)
    pipeline = build_pipeline("knn", num_cols=["temperature"], cat_cols=["seasons"], clip_negative=True)
    pipeline.fit(X, y)

    model = pipeline.named_steps["model"]
    assert isinstance(model, KNeighborsRegressor)
    assert (model.n_neighbors, model.weights, model.effective_metric_) == (10, "uniform", "euclidean")
    prep = pipeline.named_steps["prep"]
    transform = prep.named_steps["transform"]
    assert isinstance(transform.named_transformers_["num"], StandardScaler)
    ohe = transform.named_transformers_["cat"]
    assert ohe.drop_idx_ is None
    assert ohe.categories_[0].tolist() == CATEGORY_LEVELS["seasons"]

    all_seasons = pd.DataFrame({"temperature": 6.0, "seasons": CATEGORY_LEVELS["seasons"]})
    encoded = prep.transform(all_seasons)
    np.testing.assert_array_equal(encoded[:, 1:], np.eye(4))
    assert (model.predict(encoded) < 0).all()
    np.testing.assert_array_equal(pipeline.predict(all_seasons), np.zeros(4))


def test_knn_scaler_fits_only_on_each_fold():
    X = pd.DataFrame({"temperature": np.arange(200.0), "seasons": ["Winter"] * 200})
    y = pd.Series(np.arange(200.0))
    pipeline = build_pipeline("knn", num_cols=["temperature"], cat_cols=["seasons"])
    cv = make_time_series_cv(SplitConfig())

    scores = sklearn_cross_validate(
        pipeline, X, y, cv=cv, scoring="neg_root_mean_squared_error", return_estimator=True,
        error_score="raise",
    )
    for (train, _), fitted in zip(cv.split(X), scores["estimator"], strict=True):
        scale = fitted.named_steps["prep"].named_steps["transform"].named_transformers_["num"]
        assert scale.n_samples_seen_ == len(train)
        assert scale.mean_[0] == X["temperature"].iloc[train].mean()
    np.testing.assert_allclose(-scores["test_score"], cross_validate(pipeline, X, y, cv))


def test_run_accepts_knn_without_changing_the_config_schema(monkeypatch, hourly_data):
    hourly_data.attrs["dataset"] = {"source": "fixture", "path": "fixture.csv"}
    monkeypatch.setattr(pipeline_run, "load_dataset", lambda *args, **kwargs: hourly_data)
    cfg = PipelineConfig.from_dict({"model": {"name": "knn"}, "split": {"cv_gap": 2}})
    assert cfg.model == ModelConfig("knn")
    report = pipeline_run.run(cfg)
    assert report["metadata"]["config"]["model"]["params"] == {
        "n_neighbors": 10, "weights": "uniform", "metric": "euclidean"
    }
    assert len(report["cv_rmse_folds"]) == 4
    assert "test_metrics" not in report


def test_knn_keeps_its_required_standard_scaler():
    with pytest.raises(ValueError, match="только для линейных моделей"):
        build_pipeline("knn", numeric_scaler="none")
