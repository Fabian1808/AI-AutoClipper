"""Utilidades pequeñas compartidas (tiempo, archivos, texto)."""
from __future__ import annotations

import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Any


def format_seconds(seconds: float) -> str:
    """Formatea segundos como mm:ss o h:mm:ss para mostrar en la interfaz."""
    seconds = max(0.0, float(seconds or 0))
    total = int(round(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_seconds_precise(seconds: float) -> str:
    seconds = max(0.0, float(seconds or 0))
    minutes = int(seconds // 60)
    secs = seconds - minutes * 60
    return f"{minutes:02d}:{secs:04.1f}"


def format_clock(seconds: float) -> str:
    """Formato m:ss.s usado en la transcripción del prompt."""
    seconds = max(0.0, float(seconds or 0))
    minutes = int(seconds // 60)
    return f"{minutes}:{seconds - minutes * 60:04.1f}"


def format_bytes(size: int | float) -> str:
    value = float(size or 0)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TB"


def slugify(text: str, max_length: int = 48) -> str:
    text = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    text = re.sub(r"-{2,}", "-", text)
    return (text[:max_length].strip("-") or "clip")


def write_json_atomic(path: str | Path, data: Any) -> Path:
    """Escribe JSON de forma atómica para no dejar archivos corruptos si se interrumpe."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return path


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def safe_rmtree_contents(directory: str | Path, keep_names: set[str] | None = None) -> None:
    """Borra el contenido de un directorio propio de la app sin tocar el directorio raíz."""
    directory = Path(directory)
    if not directory.exists() or not directory.is_dir():
        return
    keep_names = keep_names or set()
    for entry in directory.iterdir():
        if entry.name in keep_names:
            continue
        if entry.is_dir():
            import shutil

            shutil.rmtree(entry, ignore_errors=True)
        else:
            try:
                entry.unlink()
            except OSError:
                pass
