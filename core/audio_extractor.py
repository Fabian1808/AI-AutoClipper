"""Extracción de audio y detección de silencios con FFmpeg."""
from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path

from pydantic import BaseModel

from core.errors import AudioExtractionError

logger = logging.getLogger(__name__)


class SilenceSpan(BaseModel):
    start: float
    end: float
    duration: float


def extract_audio(video_path: str | Path, wav_path: str | Path, sample_rate: int = 16000) -> Path:
    """Extrae audio mono PCM 16 kHz sin modificar el video original."""
    video_path = Path(video_path)
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-nostdin", "-i", str(video_path), "-vn",
        "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(wav_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as exc:
        raise AudioExtractionError("La extracción de audio tardó demasiado.") from exc
    if proc.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size <= 44:
        wav_path.unlink(missing_ok=True)
        raise AudioExtractionError(f"No se pudo extraer el audio: {proc.stderr.strip()[:400]}")
    return wav_path


def detect_silences(
    wav_path: str | Path, noise_db: float = -35.0, min_silence: float = 0.55
) -> list[SilenceSpan]:
    """Detecta silencios con el filtro silencedetect de FFmpeg."""
    cmd = [
        "ffmpeg", "-hide_banner", "-nostdin", "-i", str(wav_path), "-af",
        f"silencedetect=noise={noise_db}dB:d={min_silence}", "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        logger.warning("silencedetect agotó el tiempo en %s", wav_path)
        return []
    spans: list[SilenceSpan] = []
    start: float | None = None
    pattern_start = re.compile(r"silence_start:\s*(-?[0-9.]+)")
    pattern_end = re.compile(r"silence_end:\s*(-?[0-9.]+)")
    for line in proc.stderr.splitlines():
        match = pattern_start.search(line)
        if match:
            try:
                start = max(0.0, float(match.group(1)))
            except ValueError:
                start = None
            continue
        match = pattern_end.search(line)
        if match and start is not None:
            try:
                end = max(start, float(match.group(1)))
            except ValueError:
                continue
            spans.append(SilenceSpan(start=round(start, 3), end=round(end, 3), duration=round(end - start, 3)))
            start = None
    return spans
