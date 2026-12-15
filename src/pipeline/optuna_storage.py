"""Локальная SQLite и проверяемые снимки для восстановления с Drive."""

from contextlib import closing, contextmanager
from hashlib import file_digest
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import NamedTemporaryFile
from time import time_ns
from warnings import warn

import optuna
from optuna.trial import TrialState
from sqlalchemy.engine import URL


@contextmanager
def study_lock(work: Path):
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Study уже открыт другим процессом: {work}") from exc
        yield


def _check_sqlite(path: Path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError(f"SQLite quick_check: {path}")


def _checksum(path: Path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _snapshots(folder: Path):
    return sorted(folder.glob("study-*-*.sqlite3"), reverse=True)


def _copy_verified(source: Path, destination: Path, digest: str):
    with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as handle:
        temp = Path(handle.name)
    try:
        shutil.copyfile(source, temp)
        if _checksum(temp) != digest:
            raise ValueError(f"SHA-256 снимка не совпадает: {source}")
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


def snapshot(database: Path, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=database.parent, suffix=".sqlite3", delete=False) as handle:
        temp = Path(handle.name)
    try:
        with closing(sqlite3.connect(database)) as source, closing(sqlite3.connect(temp)) as target:
            source.backup(target)
        _check_sqlite(temp)
        digest = _checksum(temp)
        destination = folder / f"study-{time_ns():020d}-{digest}.sqlite3"
        _copy_verified(temp, destination, digest)
        for old in _snapshots(folder)[3:]:
            old.unlink(missing_ok=True)
    finally:
        temp.unlink(missing_ok=True)


def restore(database: Path, folder: Path | None):
    if database.exists():
        _check_sqlite(database)
        return
    if folder is None:
        return
    candidates = _snapshots(folder)
    for candidate in candidates:
        try:
            _copy_verified(candidate, database, candidate.stem.rsplit("-", 1)[1])
            _check_sqlite(database)
        except (OSError, sqlite3.Error, ValueError) as exc:
            database.unlink(missing_ok=True)
            warn(f"Снимок пропущен: {candidate.name}: {exc}", stacklevel=2)
        else:
            print(f"SQLite восстановлена из {candidate.name}", flush=True)
            return
    if candidates:
        raise RuntimeError(f"Нет валидного снимка SQLite: {folder}")


def open_study(database: Path, model: str, manifest: dict):
    storage = optuna.storages.RDBStorage(URL.create("sqlite", database=str(database.resolve())).render_as_string())
    study = optuna.create_study(
        storage=storage, study_name=model, direction="minimize", load_if_exists=True,
        pruner=optuna.pruners.NopPruner(),
    )
    existing = study.user_attrs.get("manifest")
    if existing is None and not study.trials:
        study.set_user_attr("manifest", manifest)
    elif existing != manifest or study.direction != optuna.study.StudyDirection.MINIMIZE:
        differences = sorted(key for key in manifest if (existing or {}).get(key) != manifest[key])
        raise ValueError(f"Несовместимый study {model}. Отличия: {', '.join(differences) or 'direction'}")
    recovered = study.get_trials(deepcopy=False, states=(TrialState.RUNNING,))
    for trial in recovered:
        study.tell(trial.number, state=TrialState.FAIL)
        print(f"Прерванный trial {trial.number} помечен FAIL. Кандидат будет рассчитан заново.", flush=True)
    return study, storage
