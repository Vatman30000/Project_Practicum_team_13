"""Интерфейс ноутбука 05. Рабочий процесс запускается через обычный CLI."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import asdict, dataclass
from html import escape
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from time import monotonic

from src.pipeline.optuna_spaces import MODELS, effective_space, normalize_spaces, space_for

REPOSITORY = "https://github.com/Vatman30000/Project_Practicum_team_13.git"
BRANCH = "feat/alexandr-optuna"
LEGACY_COMMIT = "fb211494ead8ff8c988776a6e7f541df134b5d14"
PYTHON_VERSION = "3.12.12"


@dataclass(frozen=True)
class Settings:
    model: str
    trials: int
    threads: int
    device: str
    verbose: int
    smoke: bool
    benchmark_first: bool
    install_gpu_xgboost: bool
    repository: str
    branch: str
    commit: str
    run_name: str
    legacy: bool
    spaces: dict
    xgboost_full: bool = False

    def validate(self):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", self.run_name):
            raise ValueError("RUN_NAME допускает буквы ASCII, цифры, дефис и подчёркивание")
        if self.commit and not re.fullmatch(r"[0-9a-f]{40}", self.commit):
            raise ValueError("COMMIT должен содержать полный SHA")
        if not self.repository or not self.branch:
            raise ValueError("Укажите REPOSITORY и BRANCH")
        if self.smoke and (self.device != "cpu" or self.trials > 3 or self.threads > 2 or self.spaces):
            raise ValueError("Для smoke выберите CPU, до 3 trials, до 2 потоков и исходные диапазоны")
        if self.legacy and (not self.commit or self.device == "auto" or self.spaces or self.benchmark_first):
            raise ValueError("Исходный runner требует закреплённый SHA, явное устройство и исходные диапазоны")

    @property
    def has_xgboost(self):
        return self.model in {"all", "xgboost"}

    @property
    def gpu_wheel(self):
        return self.has_xgboost and (self.xgboost_full or (self.device != "cpu" and self.install_gpu_xgboost))


def read_pin(pin, explicit):
    saved = pin.read_text(encoding="utf-8").strip() if pin.is_file() else ""
    if saved and explicit and saved != explicit:
        raise ValueError(f"COMMIT {explicit} отличается от сохранённого SHA {saved}. "
                         "Выберите исходный SHA или новый RUN_NAME.")
    return explicit or saved


def command(args, *, cwd, env=None, capture=False, emit=print):
    args = [str(arg) for arg in args]
    if capture:
        return subprocess.check_output(args, cwd=cwd, env=env, text=True).strip()
    with subprocess.Popen(args, cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        try:
            for line in process.stdout:
                emit(line.rstrip())
        except KeyboardInterrupt:
            process.terminate()
            raise
        if status := process.wait():
            raise subprocess.CalledProcessError(status, args)


def _environment(settings):
    threads = str(settings.threads)
    return {
        **os.environ,
        **{key: threads for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "PYTHONDONTWRITEBYTECODE": "1", "UV_CONCURRENT_INSTALLS": threads, "UV_CONCURRENT_BUILDS": "1",
    }


def _colab_python(repo, cache, settings, env, run):
    variant = "full" if settings.gpu_wheel else "cpu"
    venv = cache / f"python-{variant}"
    python = venv / "bin/python"
    lock_path = repo / "uv.lock"
    stamp = venv / ".lock-sha256"
    stamp_value = sha256(lock_path.read_bytes()).hexdigest() + " " + PYTHON_VERSION
    if stamp.is_file() and stamp.read_text() == stamp_value and python.is_file():
        return python
    if shutil.which("uv") is None:
        run(sys.executable, "-m", "pip", "install", "uv==0.10.2")
    install_env = {**env, "UV_PROJECT_ENVIRONMENT": str(venv)}
    if settings.gpu_wheel:
        run("uv", "sync", "--locked", "--extra", "optuna", "--no-dev", "--python",
            PYTHON_VERSION, cwd=repo, env=install_env)
    else:
        run("uv", "venv", "--allow-existing", "--python", PYTHON_VERSION, venv, cwd=repo)
        requirements = venv / "requirements-locked.txt"
        run("uv", "export", "--locked", "--extra", "optuna", "--no-dev", "--no-emit-project",
            "--no-emit-package", "xgboost", "--no-emit-package", "nvidia-nccl-cu13",
            "--output-file", requirements, cwd=repo)
        run("uv", "pip", "install", "--python", python, "--require-hashes", "-r", requirements, cwd=repo)
        packages = tomllib.loads(lock_path.read_text())["package"]
        xgb_version = next(package["version"] for package in packages if package["name"] == "xgboost")
        run("uv", "pip", "install", "--python", python, "--no-deps", f"xgboost-cpu=={xgb_version}", cwd=repo)
    stamp.write_text(stamp_value)
    return python


def paths_for(project, colab, run_name, *, benchmark=False):
    if colab:
        local = Path("/content/optuna-work") / run_name
        shared = local if benchmark else Path("/content/drive/MyDrive/AI Workspace/optuna") / run_name
        return local / "work", shared / "results", shared / "checkpoints"
    local = project / "runs/optuna" / run_name
    return local / "work", local / "results", local / "checkpoints"


def _mount_drive(colab):
    if colab and not (Path("/content/drive").is_mount() and Path("/content/drive/MyDrive").is_dir()):
        from google.colab import drive

        drive.mount("/content/drive")


def read_studies(output):
    """Lists every published report, including studies absent from the last run index."""
    return [
        (path.parent, json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(output.glob("**/report.json"))
        if path.resolve().is_relative_to(output.resolve())
    ]


def restore_settings(folder, report, run_name, project=None):
    manifest = report["manifest"]
    model, backend = report["model"], manifest["backend"]
    smoke = manifest["profile"] == "smoke"
    commit = manifest["code"]["commit"]
    previous = folder / "launch_settings.json"
    saved = json.loads(previous.read_text(encoding="utf-8")) if previous.is_file() else {}
    actual = manifest["space"]
    editable = {"choices", "low", "high", "step"}
    overrides = {} if smoke else normalize_spaces({
        model: {name: {key: value for key, value in spec.items() if key in editable}
                for name, spec in actual.items()}
    })
    if effective_space(model, backend, smoke, overrides) != actual:
        raise ValueError("Сохранённое пространство нельзя точно восстановить в этой версии редактора.")
    packages = manifest.get("environment", {}).get("packages", {})
    legacy = saved.get("legacy", commit == LEGACY_COMMIT)
    if "legacy" not in saved and project is not None:
        source = subprocess.run(
            ["git", "-C", str(project), "show", f"{commit}:src/pipeline/optuna_tuning.py"],
            text=True, capture_output=True, check=False,
        )
        if source.returncode == 0:
            legacy = "--spaces" not in source.stdout
    return Settings(
        model=model, trials=max(1, report["completed_search"]), threads=manifest["threads"],
        # A saved auto choice is pinned to its effective device. Its benchmark may be gone in a new runtime.
        device="cpu" if backend == "cpu" else "gpu", verbose=saved.get("verbose", 1), smoke=smoke,
        benchmark_first=saved.get("benchmark_first", False),
        install_gpu_xgboost=backend != "cpu" and model == "xgboost" and "xgboost" in packages,
        repository=saved.get("repository", REPOSITORY), branch=saved.get("branch", BRANCH),
        commit=commit, run_name=run_name, legacy=legacy,
        spaces=overrides, xgboost_full=backend == "cpu" and model == "xgboost" and "xgboost" in packages,
    )


def _save_launch(folder, settings, commit):
    data = asdict(settings) | {"commit": commit}
    with tempfile.NamedTemporaryFile(dir=folder, delete=False, mode="w", encoding="utf-8") as file:
        path = Path(file.name)
        file.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    try:
        path.replace(folder / "launch_settings.json")
    finally:
        path.unlink(missing_ok=True)



def run_action(project, colab, settings, action, emit=print, *, expected_backend=None):
    settings.validate()
    benchmarking = action == "benchmark"
    if colab and settings.device == "gpu" and settings.has_xgboost and not settings.gpu_wheel:
        raise ValueError("Для XGBoost на GPU в Colab включите установку полной сборки XGBoost")
    work, output, backup = paths_for(project, colab, settings.run_name, benchmark=benchmarking)
    env = _environment(settings)
    runtime = Path("/content/optuna-runtime") if colab else project / "runs/optuna/runtime"

    def run(*args, cwd=project, env=env, capture=False):
        return command(args, cwd=cwd, env=env, capture=capture, emit=emit)

    _mount_drive(colab and not benchmarking)
    pin = output.parent / ".commit"
    # Historical notebooks used a branch-specific pin with the same digest.
    old_pin = output.parent / f"commit-{sha256(settings.branch.encode()).hexdigest()[:12]}.txt"
    explicit = read_pin(old_pin, settings.commit)
    commit = read_pin(pin, explicit)
    defer_pin = False
    if not pin.exists() and not benchmarking:
        manifests = {
            json.loads(report.read_text(encoding="utf-8"))["manifest"]["code"]["commit"]
            for report in output.glob("**/report.json")
        }
        if manifests and (len(manifests) != 1 or (commit and commit not in manifests)):
            raise ValueError("SHA отличается от манифеста рабочего запуска. Укажите его SHA или новый RUN_NAME.")
        if manifests:
            commit = next(iter(manifests))
        elif any(backup.glob("**/study-*.sqlite3")):
            if not commit:
                raise ValueError("Найдены checkpoints без pin. Укажите SHA исходного исследования.")
            # Let the original CLI verify the database before creating a new pin.
            defer_pin = True
    if not commit:
        if colab:
            commit = run("git", "ls-remote", "--exit-code", settings.repository,
                         f"refs/heads/{settings.branch}", capture=True).split()[0]
        else:
            commit = run("git", "rev-parse", "HEAD", capture=True)
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Для checkout нужен полный SHA")
    cache = runtime / commit
    current = run("git", "rev-parse", "HEAD", capture=True)
    repo = project
    if colab or current != commit:
        repo = cache / "repo"
        if not repo.is_dir():
            cache.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=cache) as temporary:
                staged = Path(temporary) / "repo"
                origin = settings.repository if colab else project
                run("git", "clone", "--single-branch", "--branch", settings.branch, origin, staged)
                run("git", "merge-base", "--is-ancestor", commit, f"origin/{settings.branch}", cwd=staged)
                run("git", "checkout", "--detach", commit, cwd=staged)
                staged.rename(repo)
        if run("git", "rev-parse", "HEAD", cwd=repo, capture=True) != commit:
            raise ValueError(f"Checkout {repo} не соответствует {commit}")
    python = (_colab_python(repo, cache, settings, env, run) if colab else
              project / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"))
    if not python.is_file():
        raise ValueError("В checkout требуется uv sync --locked --extra optuna")
    help_text = run(python, "-m", "src.pipeline.optuna_tuning", "--help", cwd=repo, capture=True)
    if settings.legacy == ("--spaces" in help_text):
        raise ValueError("Режим runner не соответствует CLI выбранного SHA.")
    def save_pin():
        if benchmarking or pin.exists():
            return
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            with pin.open("x", encoding="utf-8") as file:
                file.write(commit + "\n")
        except FileExistsError:
            read_pin(pin, commit)

    if not defer_pin:
        save_pin()
    emit(f"Checkout {commit} · SQLite {work} · отчёты {output}")
    args = [
        python, "-u", "-m", "src.pipeline.optuna_tuning", "--model", settings.model,
        "--threads", settings.threads, "--trials", settings.trials, "--device", settings.device,
        "--output", output, "--work", work,
    ]
    if not benchmarking:
        args += ["--backup", backup]
    if benchmarking:
        args += ["--benchmark"]
    elif settings.benchmark_first:
        args += ["--benchmark-before-tuning"]
    if settings.smoke:
        args += ["--smoke"]
    if not settings.legacy:
        args += ["--verbose", settings.verbose, "--benchmark-dir", runtime / "benchmarks" / settings.run_name]
    if expected_backend and not benchmarking:
        if "--expected-backend" in help_text:
            args += ["--expected-backend", expected_backend]
        elif expected_backend != "cpu":
            # Use the pinned worker as-is, with a guard around its existing device probe.
            guard = (
                "from src.pipeline import optuna_tuning as worker\n"
                "import sys\n"
                "expected = sys.argv.pop(1)\n"
                "probe = worker.choose_backend\n"
                "def check(*args, **kwargs):\n"
                "    result = probe(*args, **kwargs)\n"
                "    if result[0] != expected:\n"
                "        raise ValueError(f'Для продолжения нужен backend {expected}, доступен {result[0]}')\n"
                "    return result\n"
                "worker.choose_backend = check\n"
                "worker.main()\n"
            )
            args[2:4] = ["-c", guard, expected_backend]

    index = output / ("benchmark_index.json" if benchmarking else "run_index.json")
    historical_log = settings.verbose == 2 and "--expected-backend" not in help_text
    logs = {}
    selected_model = None
    historical_folders = {}
    prefix = []
    models_pattern = "|".join(MODELS)

    def stream(line):
        nonlocal selected_model
        if historical_log:
            match = re.match(rf"^(?:\[\d+/\d+ · ({models_pattern})(?=[/\]])|({models_pattern}): (?:cpu|cuda|opencl),)", line)
            if match:
                selected_model = match.group(1) or match.group(2)
            if selected_model:
                logs.setdefault(selected_model, []).append(line)
                if match and "] Завершено " in line and " · " in line:
                    folder = Path(line.rsplit(" · ", 1)[-1])
                    if folder.is_dir() and folder.resolve().is_relative_to(output.resolve()):
                        historical_folders[selected_model] = folder
            else:
                prefix.append(line)
        emit(line)

    def append_history(folder, model):
        with (folder / "run.log").open("a", encoding="utf-8") as file:
            file.write("\n--- запуск закреплённого runner ---\n")
            file.write("\n".join([*prefix, *logs.get(model, [])]) + "\n")

    with tempfile.TemporaryDirectory() as temporary:
        if settings.spaces:
            path = Path(temporary) / "spaces.json"
            path.write_text(json.dumps(settings.spaces), encoding="utf-8")
            args += ["--spaces", path]
        try:
            command(args, cwd=repo, env=env, emit=stream)
        except (subprocess.CalledProcessError, KeyboardInterrupt):
            for model, folder in historical_folders.items():
                append_history(folder, model)
            raise
    if index.is_file():
        for relative in json.loads(index.read_text(encoding="utf-8")):
            folder = output / relative
            if not folder.resolve().is_relative_to(output.resolve()):
                continue
            artifact = folder / ("benchmark.json" if benchmarking else "report.json")
            item = json.loads(artifact.read_text(encoding="utf-8"))
            if not benchmarking:
                _save_launch(folder, settings, commit)
            if historical_log:
                append_history(folder, item["model"])
    if defer_pin:
        save_pin()
    return output


def show_controls(project, colab):
    import ipywidgets as widgets
    from IPython.display import HTML, display

    def row(*children):
        return widgets.Box(children, layout=widgets.Layout(
            width="100%", min_width="0", display="flex", flex_flow="row wrap", align_items="flex-start"
        ))

    hints = {
        "device": "CPU использует процессор. Auto выбирает по совместимому benchmark. GPU требует доступный ускоритель.",
        "verbose": "0 — итог, 1 — компактный прогресс, 2 — полная история и run.log в каталоге study.",
        "smoke": "Короткая проверка на CPU. До трёх trials, до двух потоков и исходные диапазоны.",
        "benchmark_first": "Перед тюнингом измеряет время на одном фолде. Для Auto нужен совместимый benchmark.",
        "install_gpu_xgboost": "Устанавливает полную сборку XGBoost в Colab для выбранного GPU или Auto.",
        "legacy": "Запускает ранний CLI из исходного закреплённого коммита с его форматом вывода.",
        "run_name": "Имя папки запуска. В ней могут храниться несколько study с разными пространствами.",
        "commit": "SHA кода исследования. При продолжении должен совпадать с сохранённой ревизией.",
        "import": "Применяет JSON с изменениями к стандартным диапазонам всех моделей.",
        "export": "Экспортирует отличия от стандартных диапазонов. Полное пространство хранится в отчёте study.",
        "reset": "Восстанавливает стандартные диапазоны в редакторе.",
    }

    def hint(key):
        return widgets.Button(description="?", tooltip=hints[key], layout=widgets.Layout(
            width="2.25rem", min_width="2.25rem", margin="0 0.3em 0 0"
        ))

    def field(control, basis="10rem", help_key=None):
        title = control.description
        control.description = ""
        control.tooltip = title
        control.layout = widgets.Layout(width="100%", min_width="0")
        label = widgets.HTML(escape(title), layout=widgets.Layout(min_width="0"))
        heading = row(label, hint(help_key)) if help_key else label
        return widgets.VBox([heading, control], layout=widgets.Layout(
            flex=f"1 1 {basis}", min_width="0", max_width="100%", margin="0 0.6em 0.55em 0"
        ))

    def button(title, **kwargs):
        return widgets.Button(description=title, layout=widgets.Layout(
            width="auto", min_width="max-content", margin="0 0.5em 0.45em 0"
        ), **kwargs)

    fields = {
        "model": widgets.Dropdown(description="Модель", options=("all", *MODELS)),
        "trials": widgets.BoundedIntText(description="Trials", min=1, max=10000, value=150),
        "threads": widgets.BoundedIntText(description="Потоки", min=1, max=128, value=2),
        "device": widgets.Dropdown(description="Устройство", options=("cpu", "auto", "gpu")),
        "verbose": widgets.Dropdown(description="VERBOSE", options=(0, 1, 2), value=1),
        "smoke": widgets.Checkbox(description="Smoke"),
        "benchmark_first": widgets.Checkbox(description="Benchmark перед тюнингом"),
        "install_gpu_xgboost": widgets.Checkbox(description="GPU-сборка XGBoost"),
        "repository": widgets.Text(description="REPOSITORY", value=REPOSITORY),
        "branch": widgets.Text(description="BRANCH", value=BRANCH),
        "commit": widgets.Text(description="COMMIT", placeholder="SHA или сохранённый pin"),
        "run_name": widgets.Text(description="RUN_NAME", value="seoul-bike-next"),
        "legacy": widgets.Checkbox(description="Исходный runner"),
    }
    editors = {}
    sections = []
    for model in MODELS:
        editors[model] = {}
        rows = []
        for name, spec in space_for(model, "cpu").items():
            if spec["kind"] == "categorical":
                options = [("None" if v is None else str(v), "null" if v is None else json.dumps(v))
                           for v in spec["choices"]]
                control = widgets.SelectMultiple(description="Допустимые значения", options=options,
                                                 value=[v for _, v in options], rows=min(5, len(options)))
                editors[model][name] = {"choices": control}
                inputs = [field(control, "8rem")]
            else:
                number = widgets.IntText if spec["kind"] == "int" else widgets.FloatText
                keys = ["low", "high"]
                if spec["kind"] == "int" and not spec.get("log"):
                    keys.append("step")
                controls = {key: number(value=spec.get(key, 1), description=label)
                            for key, label in zip(keys, ("Минимум", "Максимум", "Шаг"))}
                inputs = [field(control, "7rem") for control in controls.values()]
                editors[model][name] = controls
            conditions = [note for note in (
                "log" if spec.get("log") else "",
                " · ".join(spec["when"]) if spec.get("when") else "",
                "≤ 2**max_depth" if spec.get("depth_cap") else "",
                "CPU" if name in {"rsm", "random_strength"} else "",
                "или 0" if spec.get("zero") else "",
            ) if note]
            heading = widgets.HTML(
                f"<strong>{escape(name)}</strong>"
                + (f" <small>{escape(' · '.join(conditions))}</small>" if conditions else ""),
                layout=widgets.Layout(min_width="0"),
            )
            rows.append(widgets.VBox([heading, row(*inputs)], layout=widgets.Layout(min_width="0")))
        sections.append(widgets.VBox(rows))
    accordion = widgets.Accordion(children=sections, selected_index=None)
    for index, model in enumerate(MODELS):
        accordion.set_title(index, model)
    json_editor = widgets.Textarea(placeholder="Вставьте JSON пространства поиска",
                                   layout=widgets.Layout(width="100%", min_width="0", height="105px"))
    status = widgets.HTML()
    download = widgets.HTML()
    monitor = widgets.HTML()
    import_button = button("Импорт JSON")
    export_button = button("Экспорт JSON")
    reset_button = button("Сбросить диапазоны")
    benchmark_button = button("Benchmark")
    tune_button = button("Тюнинг", button_style="primary")
    load_button = button("Результаты запуска")
    reference_button = button("Эталон", button_style="info")
    confirm_button = button("Подтвердить запуск", button_style="warning")
    cancel_button = button("Отмена")
    review = widgets.HTML()
    confirmation = widgets.VBox([review, row(confirm_button, cancel_button)],
                                layout=widgets.Layout(display="none", min_width="0"))
    run_picker = widgets.Dropdown(description="RUN_NAME")
    study_picker = widgets.Dropdown(description="Исследование")
    study_description = widgets.HTML()
    restore_button = button("Восстановить настройки", disabled=True)
    log_button = button("Открыть run.log", disabled=True)
    picker = widgets.VBox([
        row(field(run_picker, help_key="run_name")), row(field(study_picker)),
        study_description, row(restore_button, log_button),
    ], layout=widgets.Layout(display="none", min_width="0"))
    state = {"results": None, "study": None, "busy": False}
    pending = None
    restored = None
    loading_picker = False
    catalog = {}


    def read_spaces():
        return normalize_spaces({
            model: {
                name: {key: [json.loads(value) for value in w.value] if key == "choices" else w.value
                       for key, w in controls.items()}
                for name, controls in params.items()
            } for model, params in editors.items()
        })

    def fill_spaces(overrides):
        for model, params in editors.items():
            defaults = space_for(model, "cpu")
            for name, controls in params.items():
                spec = defaults[name] | overrides.get(model, {}).get(name, {})
                for key, control in controls.items():
                    control.value = tuple(json.dumps(value) for value in spec[key]) if key == "choices" else spec.get(key, 1)

    def cancel():
        nonlocal pending
        pending = None
        confirmation.layout.display = "none"

    def dirty(change):
        if pending is not None:
            cancel()
            status.value = "Настройки изменились. Для запуска снова выберите действие."

    def preview(action):
        nonlocal pending
        if state["busy"]:
            return
        cancel()
        status.value = ""
        values = {key: w.value for key, w in fields.items()}
        settings = Settings(**values, spaces=read_spaces())
        expected_backend = None
        if restored is not None and action == "tune":
            old, backend = restored
            if (settings.model, settings.device, settings.commit, settings.run_name, settings.smoke, settings.spaces) == (
                old.model, old.device, old.commit, old.run_name, old.smoke, old.spaces
            ):
                settings = Settings(**values, spaces=settings.spaces, xgboost_full=old.xgboost_full)
                expected_backend = backend
        settings.validate()
        action_name = "Benchmark" if action == "benchmark" else "Тюнинг"
        if action == "tune" and settings.benchmark_first:
            action_name += " с предварительным benchmark"
        if settings.smoke:
            action_name += " · Smoke"
        wheel = "полная сборка XGBoost" if settings.gpu_wheel else "CPU-сборка XGBoost"
        details = [
            f"{settings.model} · устройство {settings.device} · VERBOSE {settings.verbose}",
            f"Потоки: {settings.threads}",
            f"RUN_NAME: {settings.run_name}",
            f"Репозиторий: {settings.repository}",
            f"Ветка: {settings.branch}",
            f"SHA: {settings.commit or 'из сохранённого pin или текущей ревизии'}",
        ]
        if action == "tune":
            details.insert(1, f"Целевой бюджет на модель: {settings.trials} trials")
        if settings.device == "auto":
            details.append("Устройство выбирается по совместимому benchmark")
        if settings.spaces:
            details.append("Изменены диапазоны: " + ", ".join(settings.spaces))
        if expected_backend:
            details.append(f"Backend сохранённого study: {expected_backend}")
        if settings.legacy:
            details.append("Исходный runner")
        if colab:
            details.append(wheel)
        review.value = (f"<div style='overflow-wrap:anywhere'><strong>{escape(action_name)}</strong><ul>"
                        + "".join(f"<li>{escape(item)}</li>" for item in details) + "</ul></div>")
        pending = (action, settings, expected_backend)
        confirmation.layout.display = "flex"

    def export():
        content = json.dumps(read_spaces(), ensure_ascii=False, indent=2)
        json_editor.value = content
        encoded = base64.b64encode(content.encode()).decode()
        download.value = f'<a download="optuna-spaces.json" href="data:application/json;base64,{encoded}">Скачать JSON</a>'

    def describe_study(folder, report):
        manifest = report["manifest"]
        space = folder.name if folder.name.startswith("space-") else "default"
        return (f"{report['model']} · {manifest['backend']} · "
                f"{report['counts']['COMPLETE']} trials · CV RMSE {report['best']['cv_rmse']:.3f} · "
                f"{manifest['profile']}/{space}")

    def select_study(change):
        if loading_picker:
            return
        restore_button.disabled = study_picker.value is None
        log_button.disabled = study_picker.value is None or not (study_picker.value / "run.log").is_file()
        if study_picker.value is None:
            study_description.value = ""
            return
        folder = study_picker.value
        _, output, _ = paths_for(project, colab, run_picker.value)
        state.update(results=output, study=folder)
        reference_button.button_style = ""
        load_button.button_style = "info"
        study_description.value = (
            f"<div style='overflow-wrap:anywhere'>{escape(describe_study(folder, catalog[folder]))}</div>"
        )
        status.value = "Исследование выбрано. Выполните ячейки отчёта, чтобы обновить таблицы и графики."

    def select_run(change=None):
        nonlocal loading_picker, catalog
        if loading_picker or run_picker.value is None:
            return
        _, output, _ = paths_for(project, colab, run_picker.value)
        catalog = dict(read_studies(output))
        loading_picker = True
        try:
            study_picker.options = [("Выберите исследование", None)] + [
                (describe_study(folder, report), folder) for folder, report in catalog.items()
            ]
            study_picker.value = None
        finally:
            loading_picker = False
        select_study(None)
        if not catalog:
            study_description.value = "В выбранной папке пока нет отчётов."
        elif len(catalog) == 1:
            study_picker.value = next(iter(catalog))

    def load():
        nonlocal loading_picker
        _mount_drive(colab)
        _, output, _ = paths_for(project, colab, "study-browser")
        parent = output.parent.parent
        names = sorted(path.name for path in parent.iterdir() if (path / "results").is_dir()) if parent.is_dir() else []
        if not names:
            raise ValueError(f"Нет рабочих RUN_NAME в {parent}")
        loading_picker = True
        try:
            run_picker.options = names
            current = fields["run_name"].value
            run_picker.value = current if current in names else names[0]
        finally:
            loading_picker = False
        picker.layout.display = "flex"
        select_run()

    def from_report():
        nonlocal restored
        if (folder := study_picker.value) is None:
            return
        report = catalog[folder]
        settings = restore_settings(folder, report, run_picker.value, project)
        settings.validate()
        cancel()
        if settings.trials > fields["trials"].max:
            fields["trials"].max = settings.trials
        if settings.threads > fields["threads"].max:
            fields["threads"].max = settings.threads
        for key, widget in fields.items():
            widget.value = getattr(settings, key)
        fill_spaces(settings.spaces)
        restored = (settings, report["manifest"]["backend"])
        json_editor.value = json.dumps(settings.spaces, ensure_ascii=False, indent=2)
        download.value = ""
        status.value = ("Настройки восстановлены. Увеличьте бюджет trials, затем выберите "
                        "«Тюнинг» и подтвердите запуск.")

    def show_log(text):
        monitor.value = ("<pre style='max-height:24em;overflow:auto;white-space:pre-wrap;"
                         "overflow-wrap:anywhere' tabindex='0' aria-label='Полный лог выполнения'>"
                         + escape(text) + "</pre>")

    def saved_log():
        if study_picker.value is not None:
            show_log((study_picker.value / "run.log").read_text(encoding="utf-8"))

    def select_reference():
        state.update(results=None, study=None)
        picker.layout.display = "none"
        reference_button.button_style = "info"
        load_button.button_style = ""
        status.value = "Выбран эталон. Выполните ячейки отчёта, чтобы обновить таблицы и графики."

    def invoke():
        if pending is None or state["busy"]:
            return
        action, settings, expected_backend = pending
        cancel()
        state["busy"] = True
        benchmark_button.disabled = tune_button.disabled = True
        try:
            recent = deque(maxlen=8)
            summaries = {}
            history = []
            refreshed = 0.0

            def render_history():
                nonlocal refreshed
                refreshed = monotonic()
                show_log("\n".join(history))

            def stream(line):
                if settings.verbose == 2:
                    history.append(line)
                    if monotonic() - refreshed > 0.35:
                        render_history()
                    return
                if " · ETA " in line and settings.verbose == 1:
                    latest = line
                else:
                    if "Validation RMSE" in line:
                        summaries[line.split("]", 1)[0]] = line
                    else:
                        recent.append(line)
                    latest = ""
                lines = [*summaries.values(), *recent, *([latest] if latest else [])]
                monitor.value = ("<pre style='white-space:pre-wrap;overflow-wrap:anywhere'>"
                                 + escape("\n".join(lines)) + "</pre>")

            monitor.value = ""
            try:
                path = run_action(project, colab, settings, action, emit=stream, expected_backend=expected_backend)
            finally:
                if settings.verbose == 2 and history:
                    render_history()
            if action == "tune":
                current_study = state["study"] if state["results"] == path and expected_backend else None
                state.update(results=path, study=current_study)
                reference_button.button_style = ""
                load_button.button_style = "info"
                status.value = "Выполните ячейки отчёта для просмотра результатов этого запуска."
        finally:
            state["busy"] = False
            benchmark_button.disabled = tune_button.disabled = False

    def bind(button, callback):
        def clicked(_):
            try:
                callback()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                status.value = f"<strong>{escape(str(exc))}</strong>"
        button.on_click(clicked)

    for w in fields.values():
        w.observe(dirty, "value")
    for params in editors.values():
        for controls in params.values():
            for control in controls.values():
                control.observe(dirty, "value")
    bind(reset_button, lambda: fill_spaces({}))
    bind(import_button, lambda: fill_spaces(normalize_spaces(json.loads(json_editor.value))))
    bind(export_button, export)
    bind(benchmark_button, lambda: preview("benchmark"))
    bind(tune_button, lambda: preview("tune"))
    bind(confirm_button, invoke)
    bind(cancel_button, cancel)
    bind(load_button, load)
    bind(restore_button, from_report)
    bind(log_button, saved_log)
    bind(reference_button, select_reference)
    run_picker.observe(select_run, "value")
    study_picker.observe(select_study, "value")

    spaces = widgets.VBox([
        accordion, widgets.HTML("JSON пространства поиска содержит отличия от стандартных диапазонов."),
        json_editor, row(*(widgets.HBox([control, hint(key)]) for control, key in
                          ((import_button, "import"), (export_button, "export"), (reset_button, "reset")))),
        download,
    ], layout=widgets.Layout(width="100%", min_width="0"))
    switches = []
    for key in ("smoke", "benchmark_first", "install_gpu_xgboost", "legacy"):
        switch = fields[key]
        switch.indent = False
        switch.layout = widgets.Layout(width="auto", min_width="0")
        switches.append(row(switch, hint(key)))
    advanced = widgets.VBox([
        row(field(fields["threads"]), field(fields["run_name"], "13rem", "run_name")),
        *switches,
        row(field(fields["repository"], "20rem")),
        row(field(fields["branch"], "13rem"), field(fields["commit"], "13rem", "commit")),
    ], layout=widgets.Layout(width="100%", min_width="0"))

    def closed(title, content):
        block = widgets.Accordion(children=[content], selected_index=None,
                                  layout=widgets.Layout(width="100%", min_width="0"))
        block.set_title(0, title)
        return block

    controls = widgets.VBox([
        row(*(field(fields[key], help_key=key if key in hints else None)
              for key in ("model", "trials", "device", "verbose"))),
        row(benchmark_button, tune_button),
        confirmation, status,
        row(reference_button, load_button),
        picker,
        closed("Пространства поиска", spaces),
        closed("Расширенные настройки", advanced),
        monitor,
    ], layout=widgets.Layout(width="100%", max_width="58rem", min_width="0"))
    display(controls)
    return state
