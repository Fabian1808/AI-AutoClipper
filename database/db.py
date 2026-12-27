"""Persistencia SQLite (stdlib, sin ORM) para trabajos, clips y ajustes."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config import DB_PATH, AppSettings, deep_merge_settings
from database.models import ACTIVE_DUPLICATE_STATUSES, PENDING_JOB_STATUSES, Clip, Job

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    video_hash TEXT NOT NULL,
    signature TEXT NOT NULL,
    filename TEXT NOT NULL,
    video_title TEXT NOT NULL DEFAULT '',
    stored_path TEXT NOT NULL,
    thumbnail_path TEXT,
    duration_seconds REAL NOT NULL DEFAULT 0,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    fps REAL NOT NULL DEFAULT 0,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    video_codec TEXT NOT NULL DEFAULT '',
    audio_codec TEXT,
    has_audio INTEGER NOT NULL DEFAULT 0,
    preset TEXT NOT NULL DEFAULT 'general',
    min_duration REAL NOT NULL DEFAULT 15,
    max_duration REAL NOT NULL DEFAULT 90,
    clip_count INTEGER NOT NULL DEFAULT 3,
    whisper_model TEXT NOT NULL DEFAULT 'small',
    ollama_model TEXT NOT NULL DEFAULT 'qwen2.5-coder:7b-32k',
    language TEXT NOT NULL DEFAULT 'auto',
    output_quality TEXT NOT NULL DEFAULT 'equilibrada',
    device TEXT NOT NULL DEFAULT 'auto',
    use_scene_detection INTEGER NOT NULL DEFAULT 1,
    detected_language TEXT,
    language_probability REAL,
    transcript_path TEXT,
    analysis_path TEXT,
    export_dir TEXT,
    analysis_engine TEXT,
    timings TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'queued',
    progress REAL NOT NULL DEFAULT 0,
    phase TEXT NOT NULL DEFAULT '',
    message TEXT NOT NULL DEFAULT '',
    error TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_hash_status ON jobs(video_hash, status);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at);

CREATE TABLE IF NOT EXISTS clips (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL DEFAULT 0,
    start REAL NOT NULL,
    end REAL NOT NULL,
    duration REAL NOT NULL DEFAULT 0,
    title TEXT NOT NULL DEFAULT 'Clip',
    description TEXT NOT NULL DEFAULT '',
    hook TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT 'general',
    keywords TEXT NOT NULL DEFAULT '[]',
    scores TEXT NOT NULL DEFAULT '{}',
    composite_score REAL NOT NULL DEFAULT 0,
    selected INTEGER NOT NULL DEFAULT 1,
    show_title INTEGER NOT NULL DEFAULT 1,
    title_source TEXT NOT NULL DEFAULT 'video',
    template TEXT NOT NULL DEFAULT 'moderno',
    framing_mode TEXT NOT NULL DEFAULT 'auto',
    zoom INTEGER NOT NULL DEFAULT 0,
    remove_silences INTEGER NOT NULL DEFAULT 1,
    words_per_caption INTEGER NOT NULL DEFAULT 5,
    subtitle_overrides TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'candidate',
    preview_path TEXT,
    output_path TEXT,
    srt_path TEXT,
    thumbnail_path TEXT,
    export_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_clips_job ON clips(job_id, idx);
CREATE INDEX IF NOT EXISTS idx_clips_status ON clips(status);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

JOB_COLUMNS = {
    "video_hash", "signature", "filename", "video_title", "stored_path", "thumbnail_path", "duration_seconds", "width", "height",
    "fps", "size_bytes", "video_codec", "audio_codec", "has_audio", "preset", "min_duration", "max_duration",
    "clip_count", "whisper_model", "ollama_model", "language", "output_quality", "device", "use_scene_detection",
    "detected_language", "language_probability", "transcript_path", "analysis_path", "export_dir", "analysis_engine",
    "timings", "status", "progress", "phase", "message", "error", "cancel_requested", "updated_at", "completed_at",
}
CLIP_COLUMNS = {
    "idx", "start", "end", "duration", "title", "description", "hook", "summary", "category", "keywords", "scores",
    "composite_score", "selected", "show_title", "title_source", "template", "framing_mode", "zoom", "remove_silences", "words_per_caption",
    "subtitle_overrides", "status", "preview_path", "output_path", "srt_path", "thumbnail_path", "export_error", "updated_at",
}
JSON_JOB_FIELDS = {"timings"}
BOOL_JOB_FIELDS = {"has_audio", "use_scene_detection", "cancel_requested"}
JSON_CLIP_FIELDS = {"keywords", "scores", "subtitle_overrides"}
BOOL_CLIP_FIELDS = {"selected", "show_title", "zoom", "remove_silences"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: str | Path = DB_PATH, settings_defaults: AppSettings | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.settings_defaults = settings_defaults or AppSettings()
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 30000")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA)
            self._ensure_columns(conn, "jobs", {"video_title": "TEXT NOT NULL DEFAULT ''"})
            self._ensure_columns(
                conn,
                "clips",
                {
                    "show_title": "INTEGER NOT NULL DEFAULT 1",
                    "title_source": "TEXT NOT NULL DEFAULT 'video'",
                    "subtitle_overrides": "TEXT NOT NULL DEFAULT '{}'",
                },
            )

    @staticmethod
    def _ensure_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        for name, ddl in columns.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")

    # ------------------------------------------------------------------ settings
    def get_settings(self) -> AppSettings:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = 'app'").fetchone()
        if not row:
            return self.settings_defaults.model_copy(deep=True)
        try:
            raw = json.loads(row["value"])
        except json.JSONDecodeError:
            raw = None
        settings = deep_merge_settings(raw)
        return settings

    def save_settings(self, settings: AppSettings) -> AppSettings:
        payload = json.dumps(settings.model_dump(), ensure_ascii=False)
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO settings(key, value) VALUES('app', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (payload,),
            )
        return settings

    # ---------------------------------------------------------------------- jobs
    def _job_from_row(self, row: sqlite3.Row) -> Job:
        data = dict(row)
        for key in JSON_JOB_FIELDS:
            try:
                data[key] = json.loads(data.get(key) or "{}")
            except (TypeError, json.JSONDecodeError):
                data[key] = {}
        for key in BOOL_JOB_FIELDS:
            data[key] = bool(data.get(key))
        return Job(**data)

    def insert_job(self, job: Job) -> Job:
        data = job.model_dump()
        timestamp = now_iso()
        data["created_at"] = data.get("created_at") or timestamp
        data["updated_at"] = timestamp
        for key in JSON_JOB_FIELDS:
            data[key] = json.dumps(data.get(key) or {}, ensure_ascii=False)
        for key in BOOL_JOB_FIELDS:
            data[key] = int(bool(data.get(key)))
        columns = ", ".join(data)
        placeholders = ", ".join("?" for _ in data)
        with self.connect() as conn:
            conn.execute(f"INSERT INTO jobs ({columns}) VALUES ({placeholders})", tuple(data.values()))
        return self.get_job(job.id)  # type: ignore[return-value]

    def get_job(self, job_id: str) -> Job | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._job_from_row(row) if row else None

    def update_job(self, job_id: str, **fields: Any) -> Job | None:
        clean = {k: v for k, v in fields.items() if k in JOB_COLUMNS}
        if not clean:
            return self.get_job(job_id)
        clean["updated_at"] = now_iso()
        for key in JSON_JOB_FIELDS & clean.keys():
            clean[key] = json.dumps(clean[key] or {}, ensure_ascii=False)
        for key in BOOL_JOB_FIELDS & clean.keys():
            clean[key] = int(bool(clean[key]))
        assignments = ", ".join(f"{key} = ?" for key in clean)
        with self.connect() as conn:
            conn.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", (*clean.values(), job_id))
        return self.get_job(job_id)

    def request_cancel(self, job_id: str) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE jobs SET cancel_requested = 1, updated_at = ? WHERE id = ?", (now_iso(), job_id))

    def is_cancel_requested(self, job_id: str) -> bool:
        with self.connect() as conn:
            row = conn.execute("SELECT cancel_requested FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return bool(row and row["cancel_requested"])

    def list_jobs(self, limit: int = 50, offset: int = 0) -> list[Job]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?", (limit, offset)
            ).fetchall()
        return [self._job_from_row(r) for r in rows]

    def list_pending_jobs(self) -> list[Job]:
        marks = ",".join("?" for _ in PENDING_JOB_STATUSES)
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM jobs WHERE status IN ({marks}) ORDER BY created_at ASC", PENDING_JOB_STATUSES
            ).fetchall()
        return [self._job_from_row(r) for r in rows]

    def find_active_duplicate(self, video_hash: str, signature: str) -> Job | None:
        marks = ",".join("?" for _ in ACTIVE_DUPLICATE_STATUSES)
        with self.connect() as conn:
            row = conn.execute(
                f"SELECT * FROM jobs WHERE video_hash = ? AND signature = ? AND status IN ({marks}) "
                "ORDER BY created_at DESC LIMIT 1",
                (video_hash, signature, *ACTIVE_DUPLICATE_STATUSES),
            ).fetchone()
        return self._job_from_row(row) if row else None

    def reset_interrupted_jobs(self) -> int:
        """Marca como fallidos los trabajos que quedaron a medias tras un reinicio."""
        interrupted = ("analyzing", "exporting")
        marks = ",".join("?" for _ in interrupted)
        with self.connect() as conn:
            cursor = conn.execute(
                f"UPDATE jobs SET status = 'failed', phase = 'Interrumpido', "
                "error = 'El proceso se interrumpió porque la aplicación se reinició. Vuelve a analizar el video.', "
                "message = 'Trabajo interrumpido por reinicio', updated_at = ? "
                f"WHERE status IN ({marks})",
                (now_iso(), *interrupted),
            )
            return cursor.rowcount

    def dashboard_stats(self) -> dict[str, int]:
        with self.connect() as conn:
            total_jobs = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
            processed = conn.execute("SELECT COUNT(*) FROM jobs WHERE status = 'completed'").fetchone()[0]
            pending = conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE status IN ('queued','analyzing','export_queued','exporting')"
            ).fetchone()[0]
            awaiting = conn.execute("SELECT COUNT(*) FROM jobs WHERE status = 'awaiting_review'").fetchone()[0]
            exported = conn.execute("SELECT COUNT(*) FROM clips WHERE status = 'exported' AND output_path IS NOT NULL").fetchone()[0]
            candidates = conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0]
            failed = conn.execute("SELECT COUNT(*) FROM jobs WHERE status = 'failed'").fetchone()[0]
        return {
            "total_jobs": int(total_jobs),
            "processed": int(processed),
            "pending": int(pending + awaiting),
            "exported_clips": int(exported),
            "candidates": int(candidates),
            "failed": int(failed),
        }

    # --------------------------------------------------------------------- clips
    def _clip_from_row(self, row: sqlite3.Row) -> Clip:
        data = dict(row)
        for key in JSON_CLIP_FIELDS:
            default_empty = "[]" if key == "keywords" else "{}"
            try:
                data[key] = json.loads(data.get(key) or default_empty)
            except (TypeError, json.JSONDecodeError):
                data[key] = [] if key == "keywords" else {}
        for key in BOOL_CLIP_FIELDS:
            data[key] = bool(data.get(key))
        return Clip(**data)

    def insert_clip(self, clip: Clip) -> Clip:
        data = clip.model_dump()
        timestamp = now_iso()
        data["created_at"] = data.get("created_at") or timestamp
        data["updated_at"] = timestamp
        for key in JSON_CLIP_FIELDS:
            data[key] = json.dumps(data.get(key), ensure_ascii=False)
        for key in BOOL_CLIP_FIELDS:
            data[key] = int(bool(data.get(key)))
        columns = ", ".join(data)
        placeholders = ", ".join("?" for _ in data)
        with self.connect() as conn:
            conn.execute(f"INSERT INTO clips ({columns}) VALUES ({placeholders})", tuple(data.values()))
        return self.get_clip(clip.id)  # type: ignore[return-value]

    def replace_clips(self, job_id: str, clips: list[Clip]) -> list[Clip]:
        """Reemplaza los candidatos de un trabajo de forma atómica."""
        timestamp = now_iso()
        with self.connect() as conn:
            conn.execute("DELETE FROM clips WHERE job_id = ?", (job_id,))
            for clip in clips:
                data = clip.model_dump()
                data["job_id"] = job_id
                data["created_at"] = data.get("created_at") or timestamp
                data["updated_at"] = timestamp
                for key in JSON_CLIP_FIELDS:
                    data[key] = json.dumps(data.get(key), ensure_ascii=False)
                for key in BOOL_CLIP_FIELDS:
                    data[key] = int(bool(data.get(key)))
                columns = ", ".join(data)
                placeholders = ", ".join("?" for _ in data)
                conn.execute(f"INSERT INTO clips ({columns}) VALUES ({placeholders})", tuple(data.values()))
        return self.get_clips(job_id)

    def get_clips(self, job_id: str) -> list[Clip]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM clips WHERE job_id = ? ORDER BY idx ASC", (job_id,)).fetchall()
        return [self._clip_from_row(r) for r in rows]

    def get_clip(self, clip_id: str) -> Clip | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
        return self._clip_from_row(row) if row else None

    def update_clip(self, clip_id: str, **fields: Any) -> Clip | None:
        clean = {k: v for k, v in fields.items() if k in CLIP_COLUMNS}
        if not clean:
            return self.get_clip(clip_id)
        clean["updated_at"] = now_iso()
        for key in JSON_CLIP_FIELDS & clean.keys():
            clean[key] = json.dumps(clean[key], ensure_ascii=False)
        for key in BOOL_CLIP_FIELDS & clean.keys():
            clean[key] = int(bool(clean[key]))
        assignments = ", ".join(f"{key} = ?" for key in clean)
        with self.connect() as conn:
            conn.execute(f"UPDATE clips SET {assignments} WHERE id = ?", (*clean.values(), clip_id))
        return self.get_clip(clip_id)

    def set_clip_selection(self, job_id: str, selected_ids: list[str]) -> int:
        selected = set(selected_ids)
        now = now_iso()
        with self.connect() as conn:
            rows = conn.execute("SELECT id FROM clips WHERE job_id = ?", (job_id,)).fetchall()
            for row in rows:
                conn.execute(
                    "UPDATE clips SET selected = ?, updated_at = ? WHERE id = ?",
                    (1 if row["id"] in selected else 0, now, row["id"]),
                )
        return len(selected)

    def delete_clip(self, clip_id: str) -> Clip | None:
        clip = self.get_clip(clip_id)
        if not clip:
            return None
        with self.connect() as conn:
            conn.execute("DELETE FROM clips WHERE id = ?", (clip_id,))
        return clip

    def list_exported_clips(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT c.*, j.filename AS source_filename, j.preset AS job_preset FROM clips c "
                "JOIN jobs j ON j.id = c.job_id WHERE c.status = 'exported' AND c.output_path IS NOT NULL "
                "ORDER BY c.updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            clip = self._clip_from_row(row)
            payload = clip.model_dump()
            payload["source_filename"] = row["source_filename"]
            payload["job_preset"] = row["job_preset"]
            result.append(payload)
        return result


def recover_interrupted_jobs(db: Database) -> int:
    return db.reset_interrupted_jobs()
