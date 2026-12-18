"""Пути к данным программы: в исходниках и в собранном exe (PyInstaller)."""
from __future__ import annotations

import sys
from pathlib import Path


def app_root() -> Path:
    """Корень программы: папка с examples (sys._MEIPASS у собранного exe)."""
    base = getattr(sys, "_MEIPASS", None)
    if base:
        return Path(base)
    return Path(__file__).resolve().parent.parent


def examples_dir() -> Path:
    return app_root() / "examples"


def user_dir() -> Path:
    """Рабочая папка пользователя: Документы/AeroCalc."""
    home = Path.home()
    docs = home / "Documents"
    return (docs if docs.is_dir() else home) / "AeroCalc"
