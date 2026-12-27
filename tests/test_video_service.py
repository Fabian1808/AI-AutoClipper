"""Pruebas de creación de trabajos, validación de opciones, duplicados y reinicio."""
from __future__ import annotations

from pathlib import Path

import pytest

from config import AppSettings
from core.errors import AutoClipperError, VideoValidationError
from core.video_loader import sha256_file, validate_video
from database.models import Clip, JobCreateOptions
from services import export_service, video_service
from services.video_service import (
    create_job,
    delete_job_everything,
    job_signature,
    restart_analysis,
    validate_job_options,
)

from conftest import requires_ffmpeg


def make_options(**overrides) -> JobCreateOptions:
    data = dict(
        preset="general", min_duration=15, max_duration=45, clip_count=2, whisper_model="tiny",
        ollama_model="modelo-inexistente:1b", language="es", output_quality="rapida", device="cpu",
        use_scene_detection=True,
    )
    data.update(overrides)
    return JobCreateOptions(**data)


@pytest.fixture()
def isolated_dirs(tmp_path: Path, monkeypatch):
    uploads = tmp_path / "uploads"
    temp = tmp_path / "temp"
    thumbs = tmp_path / "thumbs"
    previews = tmp_path / "previews"
    exports = tmp_path / "exports"
    for path in (uploads, temp, thumbs, previews, exports):
        path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(video_service, "UPLOADS_DIR", uploads)
    monkeypatch.setattr(video_service, "TEMP_DIR", temp)
    monkeypatch.setattr(video_service, "THUMBNAILS_DIR", thumbs)
    monkeypatch.setattr(export_service, "PREVIEWS_DIR", previews)
    monkeypatch.setattr(export_service, "THUMBNAILS_DIR", thumbs)
    return {"base": tmp_path, "uploads": uploads, "temp": temp, "thumbs": thumbs,
            "previews": previews, "exports": exports}


def _settings(tmp_path: Path) -> AppSettings:
    return AppSettings(export_dir=str(tmp_path / "exports"))


@requires_ffmpeg
def test_create_job_copies_video_and_fills_real_metadata(db, sample_video: Path, isolated_dirs):
    settings = _settings(isolated_dirs["base"])
    job, duplicated = create_job(db, sample_video, make_options(), settings)
    assert duplicated is False
    assert job.status == "queued"
    assert job.phase == "En cola"
    assert job.filename == "sample_horizontal.mp4"
    assert job.video_hash == sha256_file(sample_video)
    assert 11.7 <= job.duration_seconds <= 12.3
    assert (job.width, job.height) == (640, 360)
    assert job.has_audio is True and job.video_codec == "h264" and job.audio_codec == "aac"
    assert job.preset == "general" and job.clip_count == 2 and job.ollama_model == "modelo-inexistente:1b"
    stored = Path(job.stored_path)
    assert stored.is_file()
    assert stored.parent == isolated_dirs["uploads"] / job.id
    assert stored.name == "original.mp4"
    assert sha256_file(stored) == job.video_hash
    assert job.thumbnail_path and Path(job.thumbnail_path).is_file()
    assert Path(job.thumbnail_path).parent == isolated_dirs["thumbs"]
    assert Path(job.export_dir) == isolated_dirs["exports"] / job.id
    assert (isolated_dirs["temp"] / job.id).is_dir()
    assert db.get_job(job.id).filename == "sample_horizontal.mp4"


@requires_ffmpeg
def test_duplicate_active_job_is_reused_but_finished_one_is_not(db, sample_video: Path, isolated_dirs):
    settings = _settings(isolated_dirs["base"])
    options = make_options()
    first, dup1 = create_job(db, sample_video, options, settings)
    assert dup1 is False
    second, dup2 = create_job(db, sample_video, options, settings)
    assert dup2 is True and second.id == first.id
    assert len(db.list_jobs()) == 1
    # Distinta configuración => proyecto distinto aunque el video sea el mismo.
    other, dup3 = create_job(db, sample_video, make_options(preset="viral"), settings)
    assert dup3 is False and other.id != first.id
    # Con el primero ya terminado, se permite crear otro proyecto igual.
    db.update_job(first.id, status="awaiting_review")
    third, dup4 = create_job(db, sample_video, options, settings)
    assert dup4 is False and third.id != first.id
    assert len(db.list_jobs()) == 3


@requires_ffmpeg
def test_signature_changes_with_real_options():
    base = make_options()
    assert job_signature(base) == job_signature(make_options())
    assert job_signature(base) != job_signature(make_options(min_duration=20))
    assert job_signature(base) != job_signature(make_options(preset="educativo"))
    assert job_signature(base) != job_signature(make_options(clip_count=5))
    assert job_signature(base) != job_signature(make_options(output_quality="alta"))


@requires_ffmpeg
def test_create_job_rejects_video_without_audio_and_cleans_up(db, silent_video: Path, isolated_dirs):
    settings = _settings(isolated_dirs["base"])
    with pytest.raises(VideoValidationError, match="audio"):
        create_job(db, silent_video, make_options(), settings)
    assert db.list_jobs() == []
    assert list(isolated_dirs["uploads"].iterdir()) == []


def test_validate_job_options_rejects_invalid_values():
    validate_job_options(make_options())
    bad_cases = [
        dict(preset="desconocido"),
        dict(output_quality="extrema"),
        dict(min_duration=1),
        dict(max_duration=601),
        dict(min_duration=50, max_duration=20),
        dict(clip_count=0),
        dict(clip_count=99),
        dict(ollama_model="   "),
        dict(language="xx"),
    ]
    for bad in bad_cases:
        with pytest.raises(AutoClipperError):
            validate_job_options(make_options(**bad))


def test_restart_analysis_resets_state_and_validates(db):
    from database.models import Job

    def insert(job_id: str, status: str):
        db.insert_job(Job(
            id=job_id, video_hash="h", signature="s", filename="v.mp4", stored_path="/tmp/v.mp4",
            duration_seconds=60, width=640, height=360, fps=25, has_audio=True, status=status,
            progress=57.0, phase="Error", message="falló", error="fallo previo",
            cancel_requested=True, analysis_engine="ollama:modelo",
        ))

    insert("j_failed", "failed")
    restarted = restart_analysis(db, "j_failed")
    assert restarted.status == "queued"
    assert restarted.progress == 0.0
    assert restarted.error is None
    assert restarted.cancel_requested is False
    assert restarted.analysis_engine is None
    assert restarted.message.startswith("Análisis reencolado")

    insert("j_running", "analyzing")
    with pytest.raises(AutoClipperError, match="tarea en curso"):
        restart_analysis(db, "j_running")

    insert("j_exported", "completed")
    db.insert_clip(Clip(id="c1", job_id="j_exported", idx=0, start=0, end=20, duration=20,
                        status="exported", output_path="/tmp/x.mp4"))
    with pytest.raises(AutoClipperError, match="exportados"):
        restart_analysis(db, "j_exported")

    with pytest.raises(AutoClipperError, match="no existe"):
        restart_analysis(db, "no-existe")


@requires_ffmpeg
def test_delete_job_everything_removes_owned_files_only(db, sample_video: Path, isolated_dirs):
    settings = _settings(isolated_dirs["base"])
    job, _ = create_job(db, sample_video, make_options(), settings)
    outer = isolated_dirs["exports"] / "archivo-ajeno.txt"
    outer.write_text("no tocar", encoding="utf-8")
    export_dir = isolated_dirs["exports"] / job.id
    export_dir.mkdir(parents=True, exist_ok=True)
    mp4 = export_dir / "clip.mp4"
    mp4.write_bytes(b"mp4")
    srt = export_dir / "clip.srt"
    srt.write_text("srt", encoding="utf-8")
    db.insert_clip(Clip(id="c1", job_id=job.id, idx=0, start=0, end=10, duration=10, status="exported",
                        output_path=str(mp4), srt_path=str(srt)))
    delete_job_everything(db, job.id)
    assert db.get_job(job.id) is None
    assert db.get_clip("c1") is None
    assert not Path(job.stored_path).exists()
    assert not Path(job.thumbnail_path).exists()
    assert not mp4.exists() and not srt.exists()
    assert outer.exists()  # jamás borra archivos ajenos a la app
    # Llamar de nuevo con un id inexistente no falla.
    delete_job_everything(db, job.id)


@requires_ffmpeg
def test_inspect_matches_validator(db, sample_video: Path):
    info = video_service.inspect_video_file(sample_video, db.get_settings())
    direct = validate_video(sample_video)
    assert info.duration_seconds == direct.duration_seconds
    assert info.width == direct.width


def test_storage_usage_and_cleanup_respects_active_jobs(db, isolated_dirs, monkeypatch):
    from database.models import Job

    cache = isolated_dirs["base"] / "cache"
    previews = isolated_dirs["base"] / "previews"
    cache.mkdir(parents=True, exist_ok=True)
    previews.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(video_service, "CACHE_DIR", cache)
    monkeypatch.setattr(video_service, "TEMP_DIR", isolated_dirs["temp"])
    monkeypatch.setattr(video_service, "PREVIEWS_DIR", previews)
    monkeypatch.setattr(video_service, "UPLOADS_DIR", isolated_dirs["uploads"])
    monkeypatch.setattr(video_service, "CLIPS_DIR", isolated_dirs["exports"])

    active = db.insert_job(Job(
        id="activejob01", video_hash="hash-active", signature="s1", filename="a.mp4",
        stored_path="/tmp/a.mp4", status="analyzing",
    ))
    (isolated_dirs["temp"] / active.id).mkdir(parents=True, exist_ok=True)
    (isolated_dirs["temp"] / active.id / "keep.bin").write_bytes(b"x" * 100)
    (cache / "stale_hash").mkdir(parents=True, exist_ok=True)
    (cache / "stale_hash" / "old.bin").write_bytes(b"y" * 250)

    usage = video_service.storage_usage_summary()
    assert usage["cache"] == 250
    assert usage["temp"] == 100

    freed, skipped = video_service.cleanup_storage(db)
    assert freed == 250
    assert any("activejob01" in s for s in skipped)
    assert (isolated_dirs["temp"] / active.id / "keep.bin").exists()
    assert not (cache / "stale_hash").exists()
