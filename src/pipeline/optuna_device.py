"""Ограничение потоков и выбор проверенного backend для модели."""

import json
import math
import os
import platform
from pathlib import Path
import subprocess
from time import perf_counter

from .models import build_pipeline


def runtime_params(model, backend, threads):
    if model == "catboost":
        return {"thread_count": threads, "task_type": "CPU" if backend == "cpu" else "GPU",
                **({"devices": "0"} if backend != "cpu" else {})}
    params = {"n_jobs": threads}
    if model == "lightgbm":
        params["device_type"] = {"cpu": "cpu", "cuda": "cuda", "opencl": "gpu"}[backend]
    if model == "xgboost":
        params["device"] = backend
    return params


def _nvidia():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def hardware_signature(include_gpu):
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    gpu = _nvidia() if include_gpu else ""
    return {"cpu": cpu, "available_cpus": cores, "gpu": gpu,
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES") if include_gpu else None}


def benchmark_winner(record, signature):
    if (not record or record.get("compatibility") != signature
            or record.get("device", {}).get("requested") not in {"auto", "gpu"}):
        return None
    results = record.get("results", {})
    allowed = {"cpu", "cuda", "opencl"} if signature["model"] == "lightgbm" else {"cpu", "cuda"}
    if "cpu" not in results or set(results) - allowed:
        return None
    # A CUDA benchmark needs a result from the accelerator it detected.
    if record.get("tested_backend", "cpu") not in results:
        return None
    times = {key: item.get("seconds") for key, item in results.items()}
    if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in times.values()):
        return None
    return min(times, key=lambda key: (times[key], key != "cpu"))



def _assert_backend(pipeline, model, backend):
    if model == "xgboost" and backend != "cpu":
        booster = pipeline.named_steps["model"].get_booster()
        actual = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
        if not actual.startswith("cuda"):
            raise RuntimeError(f"XGBoost выбрал {actual} вместо CUDA")


def choose_backend(cfg, num, cat, X_train, y_train, device, threads, *, nvidia=None):
    if device == "cpu" or cfg.model.name == "random_forest":
        reason = "CPU выбран" if device == "cpu" else "Random Forest работает на CPU"
        return "cpu", {"requested": device, "reason": reason}
    from catboost import CatBoostError
    from lightgbm.basic import LightGBMError
    from xgboost.core import XGBoostError

    model = cfg.model.name
    nvidia = _nvidia() if nvidia is None else nvidia
    attempts = []
    candidates = ("cuda", "opencl") if model == "lightgbm" else ("cuda",)
    for backend in candidates:
        if not nvidia and backend == "cuda":
            attempts.append("CUDA: nvidia-smi не обнаружил NVIDIA GPU")
            continue
        try:
            params = {**cfg.model.params, **runtime_params(model, backend, threads)}
            params["iterations" if model == "catboost" else "n_estimators"] = 2
            pipeline = build_pipeline(model, params, num, cat, cfg.random_state, clip_negative=cfg.clip_negative)
            pipeline.fit(X_train.iloc[:256], y_train.iloc[:256])
            _assert_backend(pipeline, model, backend)
        except (RuntimeError, ValueError, CatBoostError, LightGBMError, XGBoostError) as exc:
            attempts.append(f"{backend}: {exc}")
        else:
            return backend, {"requested": device, "nvidia": nvidia, "attempts": attempts}
    if device == "gpu":
        raise RuntimeError(f"{model}: GPU недоступен. " + " | ".join(attempts))
    return "cpu", {"requested": device, "nvidia": nvidia, "attempts": attempts}


def benchmark(cfg, num, cat, X, y, cv, backend, threads):
    from .validation import cross_validate

    train, validation = next(cv.split(X))
    # Один и тот же первый фолд и исходные настройки с одинаковым числом деревьев.
    results = {}
    for selected in dict.fromkeys(("cpu", backend)):
        params = {**cfg.model.params, **runtime_params(cfg.model.name, selected, threads)}
        params["iterations" if cfg.model.name == "catboost" else "n_estimators"] = 50
        pipeline = build_pipeline(cfg.model.name, params, num, cat, cfg.random_state, clip_negative=cfg.clip_negative)
        started = perf_counter()
        score = cross_validate(pipeline, X, y, _OneFold(train, validation))[0]
        results[selected] = {"seconds": perf_counter() - started, "rmse": float(score), "trees": 50}
    return results


class _OneFold:
    def __init__(self, train, validation):
        self.indices = train, validation

    def split(self, X):
        yield self.indices
