"""Pruebas de la capa SQLite: configuración, trabajos, clips, duplicados y recuperación."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from config import AppSettings
from database.db import Database
from database.models import Clip, Job


def make_job(job_id: str = "job000000001", *, status: str = "queued", video_hash: str = "hash-a",
             signature: str = "sig-a", created_at: str = "2026-01-01T10:00:00+00:00") -> Job:
    return Job(
        id=job_id, video_hash=video_hash, signature=signature, filename=f"{job_id}.mp4",
        stored_path=f"/tmp/{job_id}.mp4", duration_seconds=90.0, width=1280, height=720, fps=30.0,
        has_audio=True, status=status, created_at=created_at,
    )


def make_clip(clip_id: str, job_id: str, idx: int = 0, **fields) -> Clip:
    data = dict(id=clip_id, job_id=job_id, idx=idx, start=0.0, end=30.0, duration=30.0, title=f"Clip {idx}")
    data.update(fields)
    return Clip(**data)


def test_settings_persist_across_instances(tmp_path: Path):
    db_path = tmp_path / "db.sqlite"
    db = Database(db_path, settings_defaults=AppSettings(export_dir=str(tmp_path / "exports")))
    default = db.get_settings()
    assert default.whisper_model == "small"
    assert default.allow_heuristic_fallback is False
    assert default.export_encoder == "auto"
    # Guardar cambios reales
    changed = AppSettings(
        export_dir=str(tmp_path / "salida"), ollama_model="otro-modelo:7b", whisper_model="base",
        export_quality="alta", device="cpu", allow_heuristic_fallback=True, face_sample_fps=3.5,
        default_preset="viral",
    )
    db.save_settings(changed)
    # Otra instancia sobre el mismo archivo lee lo mismo.
    db2 = Database(db_path)
    loaded = db2.get_settings()
    assert loaded.ollama_model == "otro-modelo:7b"
    assert loaded.whisper_model == "base"
    assert loaded.export_quality == "alta"
    assert loaded.device == "cpu"
    assert loaded.allow_heuristic_fallback is True
    assert loaded.face_sample_fps == 3.5
    assert loaded.default_preset == "viral"
    assert Path(loaded.export_dir) == (tmp_path / "salida").resolve()


def test_settings_validation_rejects_bad_values(tmp_path: Path):
    with pytest.raises(ValidationError):
        AppSettings(whisper_model="inventado")
    with pytest.raises(ValidationError):
        AppSettings(export_quality="maxima")
    with pytest.raises(ValidationError):
        AppSettings(export_dir="   ")
    with pytest.raises(ValidationError):
        AppSettings(ollama_temperature=2.0)
    with pytest.raises(ValidationError):
        AppSettings(face_sample_fps=0.1)


def test_corrupt_settings_row_falls_back_to_defaults(db: Database):
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO settings(key, value) VALUES('app', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (json.dumps({"whisper_model": "modelo-que-no-existe", "ollama_timeout": -5}),),
        )
    settings = db.get_settings()
    assert settings.whisper_model == "small"
    assert settings.ollama_timeout == 600


def test_job_crud_and_partial_update(db: Database):
    job = db.insert_job(make_job())
    assert job.status == "queued"
    assert job.created_at == "2026-01-01T10:00:00+00:00"
    assert job.updated_at
    assert job.timings == {}
    fetched = db.get_job(job.id)
    assert fetched is not None and fetched.filename == job.filename
    updated = db.update_job(job.id, status="analyzing", progress=42.5, phase="Transcribiendo", timings={"transcription": 3.2})
    assert updated.status == "analyzing" and updated.progress == 42.5 and updated.phase == "Transcribiendo"
    assert updated.timings == {"transcription": 3.2}
    # Campos desconocidos se ignoran sin romper.
    updated = db.update_job(job.id, no_existe="x", message="hola")
    assert updated.message == "hola"
    assert db.get_job("inexistente") is None
    assert db.update_job("inexistente", status="failed") is None


def test_list_jobs_orders_newest_first_and_limits(db: Database):
    db.insert_job(make_job("job1", created_at="2026-01-01T10:00:00+00:00"))
    db.insert_job(make_job("job2", created_at="2026-01-02T10:00:00+00:00"))
    db.insert_job(make_job("job3", created_at="2026-01-03T10:00:00+00:00"))
    assert [j.id for j in db.list_jobs()] == ["job3", "job2", "job1"]
    assert [j.id for j in db.list_jobs(limit=2)] == ["job3", "job2"]
    assert [j.id for j in db.list_jobs(limit=2, offset=2)] == ["job1"]


def test_active_duplicate_detection_depends_on_status(db: Database):
    db.insert_job(make_job("j1", status="queued", video_hash="H", signature="S"))
    assert db.find_active_duplicate("H", "S").id == "j1"
    assert db.find_active_duplicate("H", "otra") is None
    assert db.find_active_duplicate("otra", "S") is None
    # analyzing, export_queued y exporting también cuentan como activos.
    for status in ("analyzing", "export_queued", "exporting"):
        db.update_job("j1", status=status)
        assert db.find_active_duplicate("H", "S").id == "j1"
    # awaiting_review / completed / failed ya no bloquean un proyecto nuevo.
    for status in ("awaiting_review", "completed", "failed", "cancelled"):
        db.update_job("j1", status=status)
        assert db.find_active_duplicate("H", "S") is None


def test_cancel_request_flag(db: Database):
    db.insert_job(make_job("j1", status="analyzing"))
    assert db.is_cancel_requested("j1") is False
    db.request_cancel("j1")
    assert db.is_cancel_requested("j1") is True
    assert db.is_cancel_requested("no-existe") is False


def test_reset_interrupted_jobs_only_marks_running_ones(db: Database):
    db.insert_job(make_job("j_analyzing", status="analyzing"))
    db.insert_job(make_job("j_exporting", status="exporting"))
    db.insert_job(make_job("j_queued", status="queued"))
    db.insert_job(make_job("j_export_queued", status="export_queued"))
    db.insert_job(make_job("j_review", status="awaiting_review"))
    db.insert_job(make_job("j_done", status="completed"))
    assert db.reset_interrupted_jobs() == 2
    for job_id in ("j_analyzing", "j_exporting"):
        job = db.get_job(job_id)
        assert job.status == "failed"
        assert job.phase == "Interrumpido"
        assert "reinició" in job.error
    for job_id, status in (("j_queued", "queued"), ("j_export_queued", "export_queued"),
                           ("j_review", "awaiting_review"), ("j_done", "completed")):
        assert db.get_job(job_id).status == status


def test_pending_jobs_filter(db: Database):
    for job_id, status in (("a", "queued"), ("b", "analyzing"), ("c", "awaiting_review"),
                           ("d", "export_queued"), ("e", "exporting"), ("f", "completed")):
        db.insert_job(make_job(job_id, status=status, created_at=f"2026-01-01T10:0{ord(job_id) % 10}:00+00:00"))
    pending = db.list_pending_jobs()
    assert {j.id for j in pending} == {"a", "b", "c", "d", "e"}


def test_clips_replace_update_and_selection(db: Database):
    db.insert_job(make_job("j1"))
    initial = db.replace_clips("j1", [
        make_clip("c1", "j1", 0, keywords=["clave"], zoom=True, scores={"interes": 8.5}),
        make_clip("c2", "j1", 1, start=30, end=60, title="Segundo", status="exported", output_path="/tmp/x.mp4"),
    ])
    assert [c.id for c in initial] == ["c1", "c2"]
    assert initial[0].keywords == ["clave"] and initial[0].zoom is True and initial[0].scores == {"interes": 8.5}
    assert initial[1].status == "exported"
    # Reemplazo atómico: desaparecen los anteriores y se conserva el orden por idx.
    replaced = db.replace_clips("j1", [make_clip("c3", "j1", 0, title="Nuevo")])
    assert [c.id for c in db.get_clips("j1")] == ["c3"]
    assert db.get_clip("c1") is None and len(replaced) == 1
    # Actualización parcial con tipos JSON/bool.
    updated = db.update_clip("c3", status="exported", output_path="/tmp/a.mp4", thumbnail_path="/tmp/a.jpg",
                             selected=False, keywords=["uno", "dos"], zoom=True)
    assert updated.status == "exported" and updated.output_path == "/tmp/a.mp4"
    assert updated.selected is False and updated.keywords == ["uno", "dos"] and updated.zoom is True
    # Selección masiva
    db.replace_clips("j1", [make_clip("c4", "j1", 0), make_clip("c5", "j1", 1), make_clip("c6", "j1", 2)])
    assert db.set_clip_selection("j1", ["c4", "c6", "ajeno"]) == 3
    selected = {c.id: c.selected for c in db.get_clips("j1")}
    assert selected == {"c4": True, "c5": False, "c6": True}


def test_clips_cascade_when_job_deleted(db: Database):
    db.insert_job(make_job("j1"))
    db.insert_clip(make_clip("c1", "j1"))
    with db.connect() as conn:
        conn.execute("DELETE FROM jobs WHERE id = 'j1'")
    assert db.get_clip("c1") is None
    assert db.get_clips("j1") == []


def test_dashboard_stats_and_exported_clips(db: Database):
    db.insert_job(make_job("j1", status="completed"))
    db.insert_job(make_job("j2", status="analyzing"))
    db.insert_job(make_job("j3", status="awaiting_review"))
    db.insert_job(make_job("j4", status="failed"))
    db.insert_job(make_job("j5", status="export_queued"))
    db.insert_clip(make_clip("c1", "j1", 0, status="exported", output_path="/tmp/a.mp4", title="Exportado"))
    db.insert_clip(make_clip("c2", "j1", 1, status="candidate", title="Candidato"))
    db.insert_clip(make_clip("c3", "j2", 0, status="exported", title="Sin ruta"))
    stats = db.dashboard_stats()
    assert stats["total_jobs"] == 5
    assert stats["processed"] == 1
    assert stats["pending"] == 3  # analyzing + awaiting_review + export_queued
    assert stats["exported_clips"] == 1  # solo cuenta exportados con output_path
    assert stats["candidates"] == 3
    assert stats["failed"] == 1
    exported = db.list_exported_clips()
    assert len(exported) == 1
    assert exported[0]["id"] == "c1"
    assert exported[0]["source_filename"] == "j1.mp4"
    assert exported[0]["job_preset"] == "general"


def test_delete_clip_returns_removed_clip(db: Database):
    db.insert_job(make_job("j1"))
    db.insert_clip(make_clip("c1", "j1"))
    removed = db.delete_clip("c1")
    assert removed is not None and removed.id == "c1"
    assert db.get_clip("c1") is None
    assert db.delete_clip("c1") is None


def test_legacy_database_migrates_title_columns(tmp_path: Path):
    import sqlite3

    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE jobs (
            id TEXT PRIMARY KEY, video_hash TEXT NOT NULL, signature TEXT NOT NULL,
            filename TEXT NOT NULL, stored_path TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        CREATE TABLE clips (
            id TEXT PRIMARY KEY, job_id TEXT NOT NULL, idx INTEGER NOT NULL DEFAULT 0,
            start REAL NOT NULL, end REAL NOT NULL, duration REAL NOT NULL DEFAULT 0,
            title TEXT NOT NULL DEFAULT 'Clip', status TEXT NOT NULL DEFAULT 'candidate',
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        INSERT INTO jobs(id, video_hash, signature, filename, stored_path, created_at, updated_at)
        VALUES('legacy1', 'h', 's', 'old.mp4', '/tmp/old.mp4', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');
        INSERT INTO clips(id, job_id, idx, start, end, duration, title, created_at, updated_at)
        VALUES('clegacy1', 'legacy1', 0, 0, 10, 10, 'Clip viejo', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');
    """)
    conn.commit()
    conn.close()

    migrated = Database(db_path)
    job = migrated.get_job("legacy1")
    clip = migrated.get_clip("clegacy1")
    assert job is not None and job.video_title == ""
    assert clip is not None and clip.show_title is True and clip.title_source == "video"
