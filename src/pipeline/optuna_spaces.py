"""Декларативные пространства Optuna и их фактические границы."""

MODELS = ("random_forest", "catboost", "lightgbm", "xgboost")


def space_for(model: str, backend: str, smoke: bool = False) -> dict:
    trees = {"kind": "int", "low": 250, "high": 2000, "step": 50}
    rate = {"kind": "float", "low": 0.01, "high": 0.15, "log": True}

    def integer(low, high, *, log=False):
        return {"kind": "int", "low": low, "high": high, "log": log}

    def real(low, high, *, log=False, zero=False):
        return {"kind": "float", "low": low, "high": high, "log": log, "zero": zero}

    def choices(*values):
        return {"kind": "categorical", "choices": list(values)}

    if model == "random_forest":
        space = {
            "n_estimators": {"kind": "int", "low": 100, "high": 600, "step": 50},
            "max_depth": choices(4, 6, 8, 12, 16, 24, 28, None),
            "min_samples_split": integer(2, 32, log=True),
            "min_samples_leaf": integer(1, 32, log=True),
            "max_features": real(0.3, 1.0),
            "max_samples": real(0.6, 1.0),
        }
    elif model == "catboost":
        space = {
            "iterations": trees,
            "learning_rate": rate,
            "depth": integer(3, 8),
            "l2_leaf_reg": real(0.5, 30, log=True),
            "bootstrap_type": choices("Bayesian", "Bernoulli"),
            "bagging_temperature": {**real(0, 3), "when": ["bootstrap_type", "Bayesian"]},
            "subsample": {**real(0.6, 1.0), "when": ["bootstrap_type", "Bernoulli"]},
        }
        if backend == "cpu":
            space.update(random_strength=real(0, 5), rsm=real(0.6, 1.0))
    elif model == "lightgbm":
        space = {
            "n_estimators": trees,
            "learning_rate": rate,
            "max_depth": choices(-1, 4, 5, 6, 8, 10),
            "num_leaves": {**integer(7, 96), "depth_cap": "max_depth"},
            "min_child_samples": integer(5, 100, log=True),
            "subsample": real(0.6, 1.0),
            "colsample_bytree": real(0.6, 1.0),
            "reg_alpha": real(0.001, 30, log=True, zero=True),
            "reg_lambda": real(0.001, 30, log=True, zero=True),
        }
    elif model == "xgboost":
        space = {
            "n_estimators": trees,
            "learning_rate": rate,
            "max_depth": integer(3, 8),
            "min_child_weight": integer(1, 32, log=True),
            "subsample": real(0.6, 1.0),
            "colsample_bytree": real(0.6, 1.0),
            "reg_alpha": real(0.001, 30, log=True, zero=True),
            "reg_lambda": real(0.001, 30, log=True),
            "gamma": real(0.001, 100, log=True, zero=True),
        }
    else:
        raise ValueError(f"Модель не поддерживается: {model}")

    if smoke:
        count = "iterations" if model == "catboost" else "n_estimators"
        space[count] = integer(4, 8)
        depth = "depth" if model == "catboost" else "max_depth"
        space[depth] = choices(4, 6)
    return space


def _bounds(spec, params):
    high = spec["high"]
    if spec.get("depth_cap") and (depth := params[spec["depth_cap"]]) > 0:
        high = min(high, 2**depth)
    return spec["low"], high


def suggest(trial, space):
    params = {}
    for name, spec in space.items():
        if (when := spec.get("when")) and params[when[0]] != when[1]:
            continue
        if spec["kind"] == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        elif spec.get("zero") and not trial.suggest_categorical(f"{name}_enabled", [False, True]):
            params[name] = 0.0
        else:
            low, high = _bounds(spec, params)
            sampler = trial.suggest_int if spec["kind"] == "int" else trial.suggest_float
            params[name] = sampler(
                name, low, high, log=spec.get("log", False), step=spec.get("step", 1 if spec["kind"] == "int" else None)
            )
    return params


def boundary_hits(params, space):
    hits = {}
    for name, spec in space.items():
        if name not in params:
            continue
        value = params[name]
        if spec["kind"] == "categorical":
            # Sentinel depths mean unlimited, so only check finite numeric endpoints.
            finite = [v for v in spec["choices"] if type(v) is int and v > 0]
            if len(finite) < 2:
                continue
            low, high = min(finite), max(finite)
        else:
            low, high = _bounds(spec, params)
        if value == low or value == high:
            hits[name] = {"value": value, "edge": "lower" if value == low else "upper", "range": [low, high]}
    return hits


def normalize_spaces(overrides):
    """Проверяет редактируемые поля. Структуру зависимостей задаёт пайплайн."""
    import math

    if not isinstance(overrides, dict) or set(overrides) - set(MODELS):
        raise ValueError("JSON пространства должен содержать объект с именами поддерживаемых моделей")
    normalized = {}
    for model, edits in overrides.items():
        template = space_for(model, "cpu")
        if not isinstance(edits, dict) or set(edits) - set(template):
            raise ValueError(f"{model}: неизвестный параметр пространства")
        for name, changes in edits.items():
            spec = template[name]
            allowed = {"choices"} if spec["kind"] == "categorical" else {"low", "high"}
            if spec["kind"] == "int" and not spec.get("log"):
                allowed.add("step")
            if not isinstance(changes, dict) or set(changes) - allowed:
                raise ValueError(f"{model}.{name}: редактируются поля {sorted(allowed)}")
            if "choices" in changes:
                choices = changes["choices"]
                defaults = spec["choices"]
                if not isinstance(choices, list) or not choices or any(
                    not any(type(v) is type(d) and v == d for d in defaults) for v in choices
                ) or len(set(choices)) != len(choices):
                    raise ValueError(f"{model}.{name}: выберите уникальные значения из {defaults}")
                spec["choices"] = [value for value in defaults if value in choices]
            else:
                for key, value in changes.items():
                    types = (int,) if spec["kind"] == "int" else (int, float)
                    if type(value) not in types or not math.isfinite(value):
                        raise ValueError(f"{model}.{name}.{key}: требуется конечное число нужного типа")
                    spec[key] = value if spec["kind"] == "int" else float(value)
        for name, spec in template.items():
            if spec["kind"] == "categorical":
                continue
            low, high = spec["low"], spec["high"]
            step = spec.get("step", 1)
            minimum = {
                "n_estimators": 1, "iterations": 1, "depth": 1, "max_depth": 1,
                "min_samples_split": 2, "min_samples_leaf": 1, "num_leaves": 2,
                "min_child_samples": 1,
            }.get(name, 0)
            fraction = name in {"subsample", "max_samples", "max_features", "colsample_bytree", "rsm"}
            invalid = (low > high or low < minimum or step < 1
                       or (spec.get("log") and low <= 0)
                       or (fraction and not 0 < low <= high <= 1)
                       or (model == "catboost" and name == "depth" and high > 16)
                       or (name == "num_leaves" and high > 131072))
            ceilings = [high]
            if cap := spec.get("depth_cap"):
                ceilings.extend(min(high, 2**depth) for depth in template[cap]["choices"] if depth > 0)
            if spec["kind"] == "int":
                invalid |= any(ceiling < low or (ceiling - low) % step for ceiling in ceilings)
            if invalid:
                raise ValueError(f"{model}.{name}: недопустимые границы, шаг или зависимость от глубины")
        default = space_for(model, "cpu")
        changed = {name: {key: value for key, value in spec.items() if default[name].get(key, 1 if key == "step" else None) != value}
                   for name, spec in template.items() if spec != default[name]}
        if changed := {name: values for name, values in changed.items() if values}:
            normalized[model] = changed
    return normalized


def effective_space(model, backend, smoke, overrides):
    space = space_for(model, backend, smoke)
    for name, spec in space.items():
        spec.update(overrides.get(model, {}).get(name, {}))
    if model == "catboost":
        bootstrap = space["bootstrap_type"]["choices"]
        space = {name: spec for name, spec in space.items()
                 if not spec.get("when") or spec["when"][1] in bootstrap}
    return space
