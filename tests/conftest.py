"""Fixtures compartidas por las pruebas de AI AutoClipper.

Las pruebas generan sus propios videos y audios sintéticos con FFmpeg en un
directorio temporal: no dependen de archivos personales ni de Internet.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import AppSettings  # noqa: E402
from database.db import Database  # noqa: E402

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
requires_ffmpeg = pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="FFmpeg/FFprobe no están instalados")
requires_nvenc = pytest.mark.skipif(
    not (FFMPEG and subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout.count("h264_nvenc")),
    reason="FFmpeg sin h264_nvenc",
)


def run_cmd(cmd: list[str], timeout: int = 180) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    if proc.returncode != 0:
        raise RuntimeError(f"El comando falló ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-1500:]}")
    return proc


def make_video(
    path: Path,
    *,
    duration: float = 12.0,
    width: int = 640,
    height: int = 360,
    fps: int = 25,
    with_audio: bool = True,
    pattern: str = "testsrc2",
) -> Path:
    """Genera un video de prueba determinista con video + tono de audio."""
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"{pattern}=size={width}x{height}:rate={fps}:duration={duration}",
    ]
    if with_audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=330:sample_rate=48000:duration={duration}"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-g", str(fps)]
    if with_audio:
        cmd += ["-c:a", "aac", "-b:a", "96k", "-shortest"]
    else:
        cmd += ["-an"]
    cmd.append(str(path))
    run_cmd(cmd)
    return path


def make_transcript(duration: float = 12.0, word_duration: float = 0.42, gap: float = 0.06, start: float = 0.2) -> dict:
    """Transcripción sintética con timestamps por palabra (formato de Faster-Whisper)."""
    vocabulary = ["aprender", "clave", "estudiar", "método", "práctica", "resultado", "constancia", "repaso"]
    words: list[dict] = []
    t = start
    index = 0
    while t + word_duration <= duration - 0.15 and index < 120:
        token = vocabulary[index % len(vocabulary)]
        words.append({
            "start": round(t, 3), "end": round(t + word_duration, 3),
            "word": (" " if index else "") + token, "probability": 0.95,
        })
        t += word_duration + gap
        index += 1
    segments: list[dict] = []
    for seg_index in range(0, len(words), 6):
        chunk = words[seg_index:seg_index + 6]
        segments.append({
            "id": seg_index // 6,
            "start": chunk[0]["start"],
            "end": chunk[-1]["end"],
            "text": " ".join(w["word"].strip() for w in chunk),
            "words": chunk,
        })
    return {
        "language": "es",
        "language_probability": 0.99,
        "duration": duration,
        "model": "tiny",
        "device": "cpu",
        "compute_type": "int8",
        "segments": segments,
    }


@pytest.fixture(scope="session")
def media_dir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("media")


@pytest.fixture(scope="session")
def sample_video(media_dir: Path) -> Path:
    if not (FFMPEG and FFPROBE):
        pytest.skip("FFmpeg/FFprobe no están instalados")
    return make_video(media_dir / "sample_horizontal.mp4", duration=12.0, width=640, height=360, fps=25)


@pytest.fixture(scope="session")
def vertical_video(media_dir: Path) -> Path:
    if not (FFMPEG and FFPROBE):
        pytest.skip("FFmpeg/FFprobe no están instalados")
    return make_video(media_dir / "sample_vertical.mp4", duration=10.0, width=360, height=640, fps=30)


@pytest.fixture(scope="session")
def silent_video(media_dir: Path) -> Path:
    if not (FFMPEG and FFPROBE):
        pytest.skip("FFmpeg/FFprobe no están instalados")
    return make_video(media_dir / "sample_sin_audio.mp4", duration=8.0, width=320, height=180, with_audio=False)


@pytest.fixture()
def db(tmp_path: Path) -> Database:
    settings = AppSettings(export_dir=str(tmp_path / "exports"))
    return Database(tmp_path / "test.db", settings_defaults=settings)


@pytest.fixture()
def transcript() -> dict:
    return make_transcript(duration=12.0)


@pytest.fixture()
def transcript_path(tmp_path: Path, transcript: dict) -> Path:
    path = tmp_path / "transcript.json"
    path.write_text(json.dumps(transcript, ensure_ascii=False), encoding="utf-8")
    return path
