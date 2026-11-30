from __future__ import annotations

import sys
from pathlib import Path

# Добавляем корень репозитория в sys.path, чтобы импорты `src.pipeline.*`
# работали независимо от того, откуда запускается скрипт.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.run import main as run_pipeline_cli  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    """Единая точка входа в проект прогнозирования спроса на велопрокат."""
    run_pipeline_cli(argv)


if __name__ == "__main__":
    main()
