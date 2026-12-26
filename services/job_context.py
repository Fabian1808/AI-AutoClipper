"""Contexto de ejecución de una tarea en la cola (progreso y cancelación)."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from database.db import Database
from core.utils import clamp


@dataclass
class TaskContext:
    db: Database
    job_id: str
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def cancel_check(self) -> bool:
        return self.cancel_event.is_set() or self.db.is_cancel_requested(self.job_id)

    def progress(self, percent: float, phase: str, message: str = "", **fields: Any) -> None:
        payload: dict[str, Any] = {
            "progress": round(clamp(float(percent), 0.0, 100.0), 1),
            "phase": phase,
            "message": message,
        }
        payload.update(fields)
        self.db.update_job(self.job_id, **payload)
