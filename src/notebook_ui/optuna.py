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

from src.pipeline.optuna_spaces import MODELS, normalize_spaces, space_for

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
        return self.has_xgboost and self.device != "cpu" and self.install_gpu_xgboost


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


def run_action(project, colab, settings, action, emit=print):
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
    with tempfile.TemporaryDirectory() as temporary:
        if settings.spaces:
            path = Path(temporary) / "spaces.json"
            path.write_text(json.dumps(settings.spaces), encoding="utf-8")
            args += ["--spaces", path]
        run(*args, cwd=repo)
    if defer_pin:
        save_pin()
    return output


def show_controls(project, colab):
    import ipywidgets as widgets
    from IPython.display import HTML, display

    fields = {
        "model": widgets.Dropdown(description="Модель", options=("all", *MODELS)),
        "trials": widgets.BoundedIntText(description="Trials", min=1, max=10000, value=150),
        "threads": widgets.BoundedIntText(description="Потоки", min=1, max=128, value=2),
        "device": widgets.Dropdown(description="Устройство", options=("cpu", "auto", "gpu")),
        "verbose": widgets.Dropdown(description="VERBOSE", options=(0, 1, 2), value=1),
        "smoke": widgets.Checkbox(description="Smoke"),
        "benchmark_first": widgets.Checkbox(description="Benchmark перед тюнингом"),
        "install_gpu_xgboost": widgets.Checkbox(description="Полная сборка XGBoost для Colab GPU"),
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
                control = widgets.SelectMultiple(options=options, value=[v for _, v in options],
                                                 rows=min(5, len(options)))
                editors[model][name] = {"choices": control}
                inputs = [control]
            else:
                number = widgets.IntText if spec["kind"] == "int" else widgets.FloatText
                keys = ["low", "high"]
                if spec["kind"] == "int" and not spec.get("log"):
                    keys.append("step")
                inputs = [number(value=spec.get(key, 1), description=key,
                                 layout=widgets.Layout(width="155px")) for key in keys]
                editors[model][name] = dict(zip(keys, inputs))
            conditions = [note for note in (
                "log" if spec.get("log") else "",
                " · ".join(spec["when"]) if spec.get("when") else "",
                "≤ 2**max_depth" if spec.get("depth_cap") else "",
                "CPU" if name in {"rsm", "random_strength"} else "",
                "или 0" if spec.get("zero") else "",
            ) if note]
            rows.append(widgets.HBox([widgets.Label(" · ".join((name, *conditions)),
                                                    layout=widgets.Layout(width="285px")), *inputs],
                                     layout=widgets.Layout(flex_flow="row wrap")))
        sections.append(widgets.VBox(rows))
    accordion = widgets.Accordion(children=sections, selected_index=None)
    for index, model in enumerate(MODELS):
        accordion.set_title(index, model)
    json_editor = widgets.Textarea(description="JSON", layout=widgets.Layout(width="95%", height="105px"))
    output = widgets.Output()
    status = widgets.HTML()
    download = widgets.HTML()
    monitor = widgets.HTML()
    apply_button = widgets.Button(description="Применить")
    import_button = widgets.Button(description="Импорт JSON")
    export_button = widgets.Button(description="Экспорт JSON")
    reset_button = widgets.Button(description="Исходные диапазоны")
    benchmark_button = widgets.Button(description="Запустить benchmark", disabled=True)
    tune_button = widgets.Button(description="Запустить тюнинг", button_style="warning", disabled=True)
    load_button = widgets.Button(description="Открыть отчёт запуска")
    reference_button = widgets.Button(description="Открыть эталон")
    state = {"settings": None, "results": None, "busy": False, "last_action": None}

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

    def toggle_ready(ready):
        benchmark_button.disabled = tune_button.disabled = not ready

    def dirty(change):
        if not state["busy"]:
            state["settings"] = None
            toggle_ready(False)
            status.value = "Параметры изменены. Нажмите «Применить»."

    def apply():
        settings = Settings(**{key: w.value for key, w in fields.items()}, spaces=read_spaces())
        settings.validate()
        state["settings"] = settings
        state["last_action"] = None
        toggle_ready(True)
        wheel = "полная сборка XGBoost" if colab and settings.gpu_wheel else (
            "CPU-сборка XGBoost" if colab else "текущее локальное окружение")
        auto = " · auto выбирает по совместимому benchmark" if settings.device == "auto" else ""
        benchmark_first = "с benchmark" if settings.benchmark_first else "без автоматического benchmark"
        status.value = (f"<b>{settings.model}</b> · {settings.device}{auto} · {settings.trials} trials · "
                        f"{settings.threads} поток(а) · VERBOSE {settings.verbose} · {benchmark_first} · {wheel}. "
                        "Random Forest работает на CPU.")
        print(json.dumps(asdict(settings), ensure_ascii=False, indent=2))

    def export():
        content = json.dumps(read_spaces(), ensure_ascii=False, indent=2)
        json_editor.value = content
        encoded = base64.b64encode(content.encode()).decode()
        download.value = f'<a download="optuna-spaces.json" href="data:application/json;base64,{encoded}">Скачать JSON</a>'

    def load():
        run_name = fields["run_name"].value
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_name):
            raise ValueError("Недопустимый RUN_NAME")
        _mount_drive(colab)
        _, path, _ = paths_for(project, colab, run_name)
        if not path.is_dir():
            raise ValueError(f"Нет отчётов в {path}")
        state["results"] = path
        print(f"Отчёты выбраны: {path}. Выполните ячейки отчёта, чтобы обновить таблицы и графики.")

    def select_reference():
        state["results"] = None
        print("Выбран эталон. Выполните ячейки отчёта, чтобы обновить таблицы и графики.")

    def invoke(action):
        settings = state["settings"]
        if settings is None or state["busy"]:
            return
        if state["last_action"] == action:
            print("Повторный запуск требует повторного применения настроек.")
            return
        state["last_action"] = action
        state["busy"] = True
        toggle_ready(False)
        try:
            recent = deque(maxlen=30 if settings.verbose == 2 else 8)
            summaries = {}

            def stream(line):
                if " · ETA " in line and settings.verbose == 1:
                    latest = line
                else:
                    if "Validation RMSE" in line:
                        summaries[line.split("]", 1)[0]] = line
                    else:
                        recent.append(line)
                    latest = ""
                lines = [*summaries.values(), *recent, *([latest] if latest else [])]
                monitor.value = "<pre style='white-space:pre-wrap'>" + escape("\n".join(lines)) + "</pre>"

            monitor.value = ""
            path = run_action(project, colab, settings, action, emit=stream)
            if action == "tune":
                state["results"] = path
                print("Выполните ячейки отчёта для просмотра результатов этого запуска.")
        finally:
            state["busy"] = False
            toggle_ready(state["settings"] is not None)

    def bind(button, callback):
        @output.capture(clear_output=True, wait=True)
        def clicked(_):
            try:
                callback()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                print(exc)
        button.on_click(clicked)

    for w in fields.values():
        w.observe(dirty, "value")
    for params in editors.values():
        for controls in params.values():
            for control in controls.values():
                control.observe(dirty, "value")
    bind(apply_button, apply)
    bind(reset_button, lambda: fill_spaces({}))
    bind(import_button, lambda: fill_spaces(normalize_spaces(json.loads(json_editor.value))))
    bind(export_button, export)
    bind(benchmark_button, lambda: invoke("benchmark"))
    bind(tune_button, lambda: invoke("tune"))
    bind(load_button, load)
    bind(reference_button, select_reference)
    controls = widgets.VBox([*fields.values(), accordion, json_editor,
                             widgets.HBox([import_button, export_button, reset_button]), download,
                             widgets.HBox([apply_button, benchmark_button, tune_button, load_button, reference_button],
                                          layout=widgets.Layout(flex_flow="row wrap")), status, monitor, output])
    display(HTML("По умолчанию открыт эталон. Кнопки запуска активируются после применения настроек."), controls)
    return state
