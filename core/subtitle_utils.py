"""Conversión de timestamps a formatos SRT, ASS y legibles."""
from __future__ import annotations


def _quantize(seconds: float, unit: int) -> tuple[int, int, int, int]:
    total = int(round(max(0.0, float(seconds or 0.0)) * unit))
    hours, rem = divmod(total, 3600 * unit)
    minutes, rem = divmod(rem, 60 * unit)
    secs, frac = divmod(rem, unit)
    return hours, minutes, secs, frac


def format_srt_time(seconds: float) -> str:
    hours, minutes, secs, millis = _quantize(seconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_ass_time(seconds: float) -> str:
    hours, minutes, secs, centis = _quantize(seconds, 100)
    return f"{hours:d}:{minutes:02d}:{secs:02d}.{centis:02d}"


def srt_time_to_seconds(value: str) -> float:
    """Convierte 'HH:MM:SS,mmm' (o con punto) a segundos. Útil en pruebas."""
    cleaned = value.strip().replace(",", ".")
    hours, minutes, secs = cleaned.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(secs)


def ass_time_to_seconds(value: str) -> float:
    hours, minutes, secs = value.strip().split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(secs)
