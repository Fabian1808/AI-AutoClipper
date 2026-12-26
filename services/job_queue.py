"""Cola de trabajos de un solo worker para no saturar GPU/CPU ni duplicar procesamiento."""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass

from core.errors import AutoClipperError, JobCancelled
from database.db import Database
from services.analysis_service import run_analysis
from services.export_service import run_export
from services.job_context import TaskContext

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Task:
    kind: str  # "analysis" | "export"
    job_id: str
    clip_ids: tuple[str, ...] | None = None


class JobQueue:
    """Cola FIFO con un único worker: Ollama, Whisper y FFmpeg nunca compiten entre sí."""

    def __init__(self, db: Database):
        self.db = db
        self._queue: queue.Queue[Task] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._current_job_id: str | None = None
        self._current_ctx: TaskContext | None = None
        self._stop_event = threading.Event()
        self._idle = threading.Event()
        self._idle.set()

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            interrupted = self.db.reset_interrupted_jobs()
            if interrupted:
                logger.warning("Se marcaron %d trabajo(s) interrumpidos por un reinicio anterior.", interrupted)
            # Reencolar trabajos que quedaron pendientes en la base de datos, del más antiguo al más reciente.
            # Se encolan ANTES de arrancar el hilo para que `wait_until_idle` no pueda ver la cola vacía.
            pending: list[Task] = []
            for job in sorted(self.db.list_jobs(limit=500), key=lambda j: (j.created_at, j.id)):
                if job.status not in {"queued", "export_queued"}:
                    continue
                if job.cancel_requested:
                    # Cancelado antes de cerrar la app: se cierra su estado en vez de dejarlo "en cola".
                    self.db.update_job(
                        job.id, status="cancelled", phase="Cancelado",
                        message="Trabajo cancelado por el usuario antes de empezar.", cancel_requested=False,
                    )
                    continue
                if job.status == "queued":
                    pending.append(Task("analysis", job.id))
                elif job.status == "export_queued":
                    pending.append(Task("export", job.id, None))
            if pending:
                self._idle.clear()
                for task in pending:
                    self._queue.put(task)
            self._thread = threading.Thread(target=self._worker_loop, name="autoclipper-worker", daemon=True)
            self._thread.start()
            logger.info("Cola de trabajos iniciada.")

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    # -------------------------------------------------------------------- enqueue
    def enqueue_analysis(self, job_id: str) -> None:
        if self._thread is None or not self._thread.is_alive():
            self.start()
        # Marcar ocupado ANTES de encolar: si el worker termina la tarea muy rápido,
        # su señalización de inactividad no puede ser sobrescrita por un clear tardío.
        self._idle.clear()
        self._queue.put(Task("analysis", job_id))

    def enqueue_export(self, job_id: str, clip_ids: list[str] | None = None) -> None:
        if self._thread is None or not self._thread.is_alive():
            self.start()
        self._idle.clear()
        self._queue.put(Task("export", job_id, tuple(clip_ids) if clip_ids else None))

    def cancel(self, job_id: str) -> bool:
        job = self.db.get_job(job_id)
        if not job:
            return False
        with self._lock:
            # Si el worker ya tomó esta tarea, se cancela por señal cooperativa aunque la
            # base de datos aún diga "queued" (ventana entre sacar la tarea y marcarla en curso).
            if self._current_job_id == job_id:
                self.db.request_cancel(job_id)
                if self._current_ctx is not None:
                    self._current_ctx.cancel_event.set()
                logger.info("Cancelación solicitada para job=%s", job_id)
                return True
            if job.status in {"queued", "export_queued"}:
                # Aún no ha empezado: se marca cancelado de inmediato; el worker ignorará la tarea.
                self.db.update_job(
                    job_id, status="cancelled", phase="Cancelado",
                    message="Trabajo cancelado por el usuario antes de empezar.", cancel_requested=False,
                )
                logger.info("Trabajo en cola cancelado job=%s", job_id)
                return True
            if job.status in {"analyzing", "exporting"}:
                self.db.request_cancel(job_id)
                logger.info("Cancelación solicitada para job=%s", job_id)
                return True
        return False

    def current_job_id(self) -> str | None:
        with self._lock:
            return self._current_job_id

    def wait_until_idle(self, timeout: float = 60.0) -> bool:
        return self._idle.wait(timeout=timeout)

    # --------------------------------------------------------------------- worker
    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                task = self._queue.get(timeout=0.4)
            except queue.Empty:
                with self._lock:
                    if self._queue.empty() and self._current_job_id is None:
                        self._idle.set()
                continue
            ctx = TaskContext(db=self.db, job_id=task.job_id)
            with self._lock:
                self._current_job_id = task.job_id
                self._current_ctx = ctx
                self._idle.clear()
            try:
                job = self.db.get_job(task.job_id)
                if not job:
                    logger.warning("Tarea para job inexistente %s", task.job_id)
                    continue
                if job.cancel_requested or job.status == "cancelled":
                    self.db.update_job(
                        job.id,
                        status="cancelled",
                        phase="Cancelado",
                        message="Trabajo cancelado por el usuario antes de empezar.",
                        error=None,
                        cancel_requested=False,
                    )
                    continue
                if task.kind == "analysis":
                    run_analysis(self.db, ctx)
                elif task.kind == "export":
                    run_export(self.db, ctx, list(task.clip_ids) if task.clip_ids else None)
                else:
                    logger.error("Tipo de tarea desconocido: %s", task.kind)
            except JobCancelled:
                current = self.db.get_job(task.job_id)
                logger.info("Trabajo cancelado job=%s", task.job_id)
                self.db.update_job(
                    task.job_id,
                    status="cancelled",
                    phase="Cancelado",
                    message="Trabajo cancelado por el usuario.",
                    error=None,
                    cancel_requested=False,
                    progress=current.progress if current else 0.0,
                )
            except AutoClipperError as exc:
                logger.warning("Trabajo fallido job=%s: %s", task.job_id, exc)
                self.db.update_job(
                    task.job_id,
                    status="failed",
                    phase="Error",
                    message=str(exc)[:500],
                    error=str(exc),
                    cancel_requested=False,
                )
            except Exception as exc:  # pragma: no cover - salvaguarda del worker
                logger.exception("Error interno en job=%s", task.job_id)
                self.db.update_job(
                    task.job_id,
                    status="failed",
                    phase="Error interno",
                    message="Error interno inesperado. Revisa logs/app.log para más detalles.",
                    error=f"{type(exc).__name__}: {exc}",
                    cancel_requested=False,
                )
            finally:
                with self._lock:
                    self._current_job_id = None
                    self._current_ctx = None
                    if self._queue.empty():
                        self._idle.set()
                self._queue.task_done()
        with self._lock:
            if self._current_job_id is None:
                self._idle.set()
