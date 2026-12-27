"""Modelos Pydantic compartidos por la base de datos y los servicios."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

JobStatus = Literal[
    "queued",
    "analyzing",
    "awaiting_review",
    "export_queued",
    "exporting",
    "completed",
    "failed",
    "cancelled",
]
ClipStatus = Literal["candidate", "preview", "exported", "failed"]
TitleSource = Literal["video", "clip", "both"]

PROCESSING_JOB_STATUSES: tuple[str, ...] = ("queued", "analyzing", "export_queued", "exporting")
PENDING_JOB_STATUSES: tuple[str, ...] = ("queued", "analyzing", "awaiting_review", "export_queued", "exporting")
ACTIVE_DUPLICATE_STATUSES: tuple[str, ...] = ("queued", "analyzing", "export_queued", "exporting")


class Job(BaseModel):
    id: str
    video_hash: str
    signature: str
    filename: str
    video_title: str = ""
    stored_path: str
    thumbnail_path: str | None = None
    duration_seconds: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    size_bytes: int = 0
    video_codec: str = ""
    audio_codec: str | None = None
    has_audio: bool = False

    preset: str = "general"
    min_duration: float = 15.0
    max_duration: float = 90.0
    clip_count: int = 3
    whisper_model: str = "small"
    ollama_model: str = "qwen2.5-coder:7b-32k"
    language: str = "auto"
    output_quality: str = "equilibrada"
    device: str = "auto"
    use_scene_detection: bool = True

    detected_language: str | None = None
    language_probability: float | None = None
    transcript_path: str | None = None
    analysis_path: str | None = None
    export_dir: str | None = None
    analysis_engine: str | None = None
    timings: dict[str, float] = Field(default_factory=dict)

    status: JobStatus = "queued"
    progress: float = 0.0
    phase: str = "En cola"
    message: str = ""
    error: str | None = None
    cancel_requested: bool = False
    created_at: str = ""
    updated_at: str = ""
    completed_at: str | None = None


class Clip(BaseModel):
    id: str
    job_id: str
    idx: int = 0
    start: float
    end: float
    duration: float = 0.0
    title: str = "Clip"
    description: str = ""
    hook: str = ""
    summary: str = ""
    category: str = "general"
    keywords: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    composite_score: float = 0.0

    selected: bool = True
    show_title: bool = True
    title_source: TitleSource = "video"
    template: str = "moderno"
    framing_mode: str = "auto"
    zoom: bool = False
    remove_silences: bool = True
    words_per_caption: int = 5
    subtitle_overrides: dict[str, str] = Field(default_factory=dict)

    status: ClipStatus = "candidate"
    preview_path: str | None = None
    output_path: str | None = None
    srt_path: str | None = None
    thumbnail_path: str | None = None
    export_error: str | None = None
    created_at: str = ""
    updated_at: str = ""

    def safe_duration(self, max_duration: float | None = None) -> float:
        end = self.end if max_duration is None else min(self.end, max_duration)
        return max(0.0, end - max(0.0, self.start))


class JobCreateOptions(BaseModel):
    preset: str = "general"
    min_duration: float = 15.0
    max_duration: float = 90.0
    clip_count: int = 3
    whisper_model: str = "small"
    ollama_model: str = "qwen2.5-coder:7b-32k"
    language: str = "auto"
    output_quality: str = "equilibrada"
    device: str = "auto"
    use_scene_detection: bool = True
    video_title: str = ""

    def signature_payload(self) -> dict[str, Any]:
        payload = self.model_dump()
        # El título editable no altera la firma de análisis duplicado.
        payload.pop("video_title", None)
        return payload
