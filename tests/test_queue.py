"""Pruebas de la cola de trabajos: FIFO, un solo worker, cancelación, fallos y recuperación."""
from __future__ import annotations

import threading
import time

import pytest

from core.errors import AutoClipperError, JobCancelled
from database.models import Job
from services import job_queue as job_queue_module
from services.job_queue import JobQueue


def insert_job(db, job_id: str, status: str = "awaiting_review", created_at: str | None = None) -> None:
    db.insert_job(Job(
        id=job_id, video_hash=f"h-{job_id}", signature=f"s-{job_id}", filename=f"{job_id}.mp4",
        stored_path=f"/tmp/{job_id}.mp4", duration_seconds=60, width=640, height=360, fps=25,
        has_audio=True, status=status,
        created_at=created_at or f"2026-01-01T10:00:{job_id[-2:].zfill(2) if job_id[-2:].isdigit() else '00'}+00:00",
    ))


@pytest.fixture()
def fakes(monkeypatch):
    """Sustituye el análisis y la exportación reales por funciones controladas."""
    calls: list[tuple] = []
    hooks: dict = {"analysis": None, "export": None}

    def fake_analysis(db, ctx):
        calls.append(("analysis", ctx.job_id, job_queue_module.threading.current_thread().name))
        if ctx.cancel_check():
            raise JobCancelled("cancelado")
        hook = hooks["analysis"]
        if hook:
            hook(db, ctx)
        else:
            db.update_job(ctx.job_id, status="awaiting_review", progress=100.0, phase="Listo para revisar")

    def fake_export(db, ctx, clip_ids=None):
        calls.append(("export", ctx.job_id, tuple(clip_ids or ())))
        if ctx.cancel_check():
            raise JobCancelled("cancelado")
        hook = hooks["export"]
        if hook:
            hook(db, ctx)
        else:
            db.update_job(ctx.job_id, status="completed", progress=100.0, phase="Exportación completada")

    monkeypatch.setattr(job_queue_module, "run_analysis", fake_analysis)
    monkeypatch.setattr(job_queue_module, "run_export", fake_export)
    return calls, hooks


def test_queue_processes_fifo_with_a_single_worker(db, fakes):
    calls, _hooks = fakes
    for idx, job_id in enumerate(("j01", "j02", "j03")):
        insert_job(db, job_id)
    queue = JobQueue(db)
    queue.start()
    try:
        queue.enqueue_analysis("j01")
        queue.enqueue_export("j02", ["c1", "c2"])
        queue.enqueue_analysis("j03")
        assert queue.wait_until_idle(timeout=10.0)
    finally:
        queue.stop(timeout=2.0)
    assert [c[:2] for c in calls] == [("analysis", "j01"), ("export", "j02"), ("analysis", "j03")]
    assert calls[1][2] == ("c1", "c2")
    # Un único hilo worker para todo (nunca compiten Ollama/Whisper/FFmpeg).
    assert calls[0][2] == "autoclipper-worker"  # analysis: (kind, job_id, nombre del hilo)
    assert calls[2][2] == "autoclipper-worker"
    assert threading.active_count() >= 1
    assert db.get_job("j01").status == "awaiting_review"
    assert db.get_job("j02").status == "completed"
    assert db.get_job("j03").status == "awaiting_review"
    assert queue.current_job_id() is None


def test_queue_continues_after_autoclipper_error(db, fakes):
    _calls, hooks = fakes

    def boom(db, ctx):
        if ctx.job_id == "j01":
            raise AutoClipperError("fallo controlado de prueba")
        db.update_job(ctx.job_id, status="awaiting_review", progress=100.0, phase="Listo para revisar")

    hooks["analysis"] = boom
    insert_job(db, "j01")
    insert_job(db, "j02")
    queue = JobQueue(db)
    queue.start()
    try:
        queue.enqueue_analysis("j01")
        queue.enqueue_analysis("j02")
        assert queue.wait_until_idle(timeout=10.0)
    finally:
        queue.stop(timeout=2.0)
    failed = db.get_job("j01")
    assert failed.status == "failed"
    assert failed.error == "fallo controlado de prueba"
    assert failed.message == "fallo controlado de prueba"
    assert failed.phase == "Error"
    assert failed.cancel_requested is False
    # El segundo trabajo no se ve afectado por el fallo del primero.
    assert db.get_job("j02").status == "awaiting_review"


def test_queue_unexpected_exception_marks_failed_without_leaking_details(db, fakes):
    _calls, hooks = fakes

    def boom(db, ctx):
        raise RuntimeError("detalle interno secreto")

    hooks["analysis"] = boom
    insert_job(db, "j01")
    queue = JobQueue(db)
    queue.start()
    try:
        queue.enqueue_analysis("j01")
        assert queue.wait_until_idle(timeout=10.0)
    finally:
        queue.stop(timeout=2.0)
    job = db.get_job("j01")
    assert job.status == "failed"
    assert job.phase == "Error interno"
    assert "detalle interno secreto" not in job.message
    assert "RuntimeError" in job.error


def test_cancel_running_job_stops_at_safe_point(db, fakes):
    _calls, hooks = fakes
    started = threading.Event()

    def long_running(db, ctx):
        if ctx.job_id != "j01":
            db.update_job(ctx.job_id, status="awaiting_review", progress=100.0, phase="Listo para revisar")
            return
        started.set()
        deadline = time.time() + 10
        while time.time() < deadline:
            if ctx.cancel_check():
                raise JobCancelled("cancelado por el usuario")
            time.sleep(0.02)
        raise AssertionError("no se solicitó la cancelación a tiempo")

    hooks["analysis"] = long_running
    insert_job(db, "j01")
    insert_job(db, "j02")
    queue = JobQueue(db)
    queue.start()
    try:
        queue.enqueue_analysis("j01")
        queue.enqueue_analysis("j02")
        assert started.wait(timeout=5.0)
        assert queue.current_job_id() == "j01"
        assert queue.cancel("j01") is True
        # El segundo trabajo encolado sigue su curso.
        assert queue.wait_until_idle(timeout=10.0)
    finally:
        queue.stop(timeout=2.0)
    cancelled = db.get_job("j01")
    assert cancelled.status == "cancelled"
    assert cancelled.cancel_requested is False
    assert cancelled.phase == "Cancelado"
    assert db.get_job("j02").status == "awaiting_review"


def test_cancel_job_still_queued_in_db_is_immediate(db, fakes):
    insert_job(db, "j01", status="queued")
    insert_job(db, "j02", status="awaiting_review")
    queue = JobQueue(db)
    # Sin worker: el trabajo aún no ha empezado.
    assert queue.cancel("j02") is False
    assert queue.cancel("no-existe") is False
    assert queue.cancel("j01") is True
    job = db.get_job("j01")
    assert job.status == "cancelled"
    assert job.message == "Trabajo cancelado por el usuario antes de empezar."


def test_start_recovers_pending_jobs_and_marks_interrupted(db, fakes):
    calls, _hooks = fakes
    insert_job(db, "j01", status="queued", created_at="2026-01-01T10:00:01+00:00")
    insert_job(db, "j02", status="export_queued", created_at="2026-01-01T10:00:02+00:00")
    insert_job(db, "j03", status="analyzing", created_at="2026-01-01T10:00:03+00:00")
    insert_job(db, "j04", status="exporting", created_at="2026-01-01T10:00:04+00:00")
    insert_job(db, "j05", status="completed", created_at="2026-01-01T10:00:05+00:00")
    # Un trabajo cancelado antes del reinicio no debe reencolarse.
    insert_job(db, "j06", status="queued", created_at="2026-01-01T10:00:00+00:00")
    db.request_cancel("j06")
    queue = JobQueue(db)
    queue.start()
    try:
        assert queue.wait_until_idle(timeout=10.0)
    finally:
        queue.stop(timeout=2.0)
    # Primero el más antiguo (j01), luego j02; j06 cancelado no se ejecuta.
    assert [c[:2] for c in calls] == [("analysis", "j01"), ("export", "j02")]
    assert db.get_job("j01").status == "awaiting_review"
    assert db.get_job("j02").status == "completed"
    for job_id in ("j03", "j04"):
        job = db.get_job(job_id)
        assert job.status == "failed" and job.phase == "Interrumpido"
    assert db.get_job("j05").status == "completed"
    assert db.get_job("j06").status == "cancelled"


def test_wait_until_idle_returns_false_when_timeout_is_zero(db, fakes):
    queue = JobQueue(db)
    queue._idle.clear()  # simula trabajo en curso
    assert queue.wait_until_idle(timeout=0.05) is False
