import json
from pathlib import Path

from src.pipeline import importance_experiment as experiment
from src.pipeline.validation import chronological_split


def test_importance_generates_features_only_after_split(monkeypatch, tmp_path, hourly_data):
    root = Path(__file__).resolve().parents[1]
    manifest_path = Path("configs/experiments/feature_engineering.json")
    reference_path = Path("results/reference/feature_engineering.json")
    manifest = json.loads((root / manifest_path).read_text())
    reference = json.loads((root / reference_path).read_text())
    cfg = experiment.PipelineConfig.from_dict(manifest["base"])
    train, validation, _ = chronological_split(hourly_data, cfg.split)
    for name, frame in (("train", train), ("validation", validation)):
        reference["splits"][name] = {
            "rows": len(frame),
            "start": frame["timestamp"].iloc[0].isoformat(),
            "end": frame["timestamp"].iloc[-1].isoformat(),
        }
    for path, data in ((manifest_path, manifest), (reference_path, reference)):
        (tmp_path / path.parent).mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(json.dumps(data))

    hourly_data.attrs["dataset"] = {"sha256": reference["dataset_sha256"]}
    monkeypatch.setattr(experiment, "load_dataset", lambda *args, **kwargs: hourly_data)
    monkeypatch.setattr(experiment, "SELECTED_RUNS", ("ridge__control",))
    monkeypatch.setattr(experiment, "REPEATS", 2)
    add_features = experiment.add_features
    expected_partitions = iter((train.index, validation.index))

    def checked_add_features(frame, config):
        assert frame.index.equals(next(expected_partitions))
        return add_features(frame, config)

    monkeypatch.setattr(experiment, "add_features", checked_add_features)
    experiment.run_importance(tmp_path)
    assert list(expected_partitions) == []
