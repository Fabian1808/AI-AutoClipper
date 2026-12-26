"""Pruebas de importación/validación de video (FFprobe real, archivos reales)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from core.errors import VideoValidationError
from core.video_loader import (
    extract_thumbnail,
    ffprobe_json,
    human_filename,
    sha256_file,
    validate_video,
)
from services.video_service import describe_video, inspect_video_file

from conftest import requires_ffmpeg


@requires_ffmpeg
def test_validate_horizontal_video_metadata(sample_video: Path):
    info = validate_video(sample_video)
    assert info.filename == "sample_horizontal.mp4"
    assert 11.7 <= info.duration_seconds <= 12.3
    assert (info.width, info.height) == (640, 360)
    assert 24.5 <= info.fps <= 25.5
    assert info.video_codec == "h264"
    assert info.audio_codec == "aac"
    assert info.has_audio is True
    assert info.orientation == "horizontal"
    assert info.size_bytes == sample_video.stat().st_size
    assert info.size_bytes > 1000


@requires_ffmpeg
def test_validate_vertical_video_orientation(vertical_video: Path):
    info = validate_video(vertical_video)
    assert info.orientation == "vertical"
    assert info.height > info.width
    assert info.width == 360 and info.height == 640


@requires_ffmpeg
def test_video_without_audio_is_rejected(silent_video: Path):
    with pytest.raises(VideoValidationError) as exc:
        validate_video(silent_video)
    assert "audio" in str(exc.value).lower()


def test_missing_file_is_rejected(tmp_path: Path):
    with pytest.raises(VideoValidationError, match="no existe"):
        validate_video(tmp_path / "no_existe.mp4")


def test_unsupported_extension_is_rejected(tmp_path: Path):
    bogus = tmp_path / "notas.txt"
    bogus.write_text("hola", encoding="utf-8")
    with pytest.raises(VideoValidationError, match="no soportado"):
        validate_video(bogus)


def test_empty_file_is_rejected(tmp_path: Path):
    empty = tmp_path / "vacio.mp4"
    empty.write_bytes(b"")
    with pytest.raises(VideoValidationError, match="vacío"):
        validate_video(empty)


def test_corrupt_video_is_rejected(tmp_path: Path):
    corrupt = tmp_path / "corrupto.mp4"
    corrupt.write_bytes(b"esto no es un video" * 50)
    with pytest.raises(VideoValidationError):
        validate_video(corrupt)


@requires_ffmpeg
def test_max_upload_limit_is_enforced(sample_video: Path):
    with pytest.raises(VideoValidationError, match="límite"):
        validate_video(sample_video, max_upload_mb=0.001)


@requires_ffmpeg
def test_sha256_and_ffprobe(sample_video: Path):
    expected = hashlib.sha256(sample_video.read_bytes()).hexdigest()
    assert sha256_file(sample_video) == expected
    probe = ffprobe_json(sample_video)
    assert any(s.get("codec_type") == "video" for s in probe["streams"])
    assert any(s.get("codec_type") == "audio" for s in probe["streams"])


@requires_ffmpeg
def test_extract_thumbnail_creates_jpeg(sample_video: Path, tmp_path: Path):
    thumb = extract_thumbnail(sample_video, tmp_path / "thumb.jpg", at_seconds=2.0)
    assert thumb is not None and thumb.is_file()
    assert thumb.stat().st_size > 500
    assert thumb.read_bytes()[:2] == b"\xff\xd8"  # cabecera JPEG


@requires_ffmpeg
def test_describe_video_and_inspect(sample_video: Path, db):
    settings = db.get_settings()
    info = inspect_video_file(sample_video, settings)
    text = describe_video(info)
    assert "640×360" in text
    assert "horizontal" in text
    assert "H264" in text


def test_human_filename_normalizes_spaces():
    assert human_filename("  Mi   Video  Final.mp4 ") == "Mi Video Final.mp4"
    assert human_filename("   ") == "video"
