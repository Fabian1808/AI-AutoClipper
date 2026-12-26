"""Servicio de transcripción con caché por hash de video y escritura de JSON/SRT."""
from __future__ import annotations

import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable

from config import CACHE_DIR, TEMP_DIR
from core.audio_extractor import detect_silences, extract_audio
from core.errors import AutoClipperError, JobCancelled, TranscriptionError
from core.transcriber import (
    TranscriptionResult,
    transcript_plain_text,
    transcript_to_srt,
    transcribe_audio,
)
from core.utils import read_json, write_json_atomic
from database.db import Database
from database.models import Job

logger = logging.getLogger(__name__)
CACHE_VERSION = "v1"


class TranscriptionService:
    def __init__(self, db: Database):
        self.db = db

    def transcribe_job(
        self,
        job: Job,
        ctx,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> TranscriptionResult:
        """Obtiene la transcripción (caché o Whisper) y la persiste en JSON y SRT."""
        started = time.perf_counter()
        cache_dir = CACHE_DIR / job.video_hash
        cache_dir.mkdir(parents=True, exist_ok=True)
        lang = job.language or "auto"
        cache_path = cache_dir / f"transcript_{CACHE_VERSION}_{job.whisper_model}_{lang}.json"
        job_temp = TEMP_DIR / job.id
        job_temp.mkdir(parents=True, exist_ok=True)

        def report(fraction: float, message: str) -> None:
            if progress_cb:
                progress_cb(max(0.0, min(1.0, fraction)), message)

        cached = self._load_cached_transcript(cache_path, job)
        if cached is not None:
            transcript = cached
            note = "Transcripción reutilizada desde la caché del video."
            device = str(transcript.get("device") or "cache")
            compute_type = str(transcript.get("compute_type") or "cache")
            logger.info("Transcripción cacheada reutilizada para job=%s (%s)", job.id, cache_path.name)
            report(1.0, note)
        else:
            report(0.0, "Extrayendo audio del video…")
            audio_path = cache_dir / "audio16k.wav"
            if not (audio_path.is_file() and audio_path.stat().st_size > 44):
                temp_audio = cache_dir / f"audio16k.{os.getpid()}.tmp.wav"
                try:
                    extract_audio(job.stored_path, temp_audio, sample_rate=16000)
                    os.replace(temp_audio, audio_path)
                finally:
                    temp_audio.unlink(missing_ok=True)
            silences = detect_silences(audio_path)
            report(0.08, f"Audio extraído ({len(silences)} silencio(s) detectado(s)). Iniciando Whisper…")
            if ctx.cancel_check():
                raise JobCancelled("Trabajo cancelado antes de transcribir")

            def whisper_progress(fraction: float, message: str) -> None:
                report(0.08 + 0.92 * fraction, message)

            result = transcribe_audio(
                audio_path,
                video_duration=job.duration_seconds,
                model_size=job.whisper_model,
                requested_device=job.device,
                compute_type="auto",
                language=None if lang == "auto" else lang,
                progress_cb=whisper_progress,
                cancel_check=ctx.cancel_check,
            )
            transcript = result.transcript
            transcript["silences"] = [s.model_dump() for s in silences]
            transcript["cache_version"] = CACHE_VERSION
            transcript["video_hash"] = job.video_hash
            note = result.note
            device = result.device
            compute_type = result.compute_type
            try:
                write_json_atomic(cache_path, transcript)
            except OSError:
                logger.warning("No se pudo escribir la caché de transcripción %s", cache_path, exc_info=True)
            report(1.0, "Transcripción completada.")

        transcript_path = job_temp / "transcript.json"
        write_json_atomic(transcript_path, transcript)
        srt_path = job_temp / "transcript.srt"
        srt_path.write_text(transcript_to_srt(transcript), encoding="utf-8")
        (job_temp / "transcript.txt").write_text(transcript_plain_text(transcript), encoding="utf-8")
        # Copia de la transcripción en la caché también como JSON/SRT "oficial" del trabajo.
        self.db.update_job(
            job.id,
            transcript_path=str(transcript_path),
            detected_language=transcript.get("language"),
            language_probability=transcript.get("language_probability"),
        )
        elapsed = time.perf_counter() - started
        logger.info(
            "Transcripción job=%s lista en %.1fs (cached=%s, device=%s, lang=%s)",
            job.id, elapsed, cached is not None, device, transcript.get("language"),
        )
        return TranscriptionResult(
            transcript=transcript,
            device=str(device),
            compute_type=str(compute_type),
            note=note,
            cached=cached is not None,
        )

    @staticmethod
    def _load_cached_transcript(cache_path: Path, job: Job) -> dict[str, Any] | None:
        if not cache_path.is_file():
            return None
        try:
            data = read_json(cache_path)
        except Exception:
            logger.warning("Caché de transcripción ilegible: %s", cache_path)
            return None
        if not isinstance(data, dict) or not data.get("segments"):
            return None
        try:
            transcript_duration = float(data.get("duration", 0.0))
            if transcript_duration > 0 and abs(transcript_duration - job.duration_seconds) > 2.0:
                logger.info("Caché de transcripción con duración distinta; se ignora.")
                return None
            if job.language and job.language != "auto" and data.get("language") != job.language:
                logger.info("Caché de transcripción en otro idioma; se ignora.")
                return None
        except (TypeError, ValueError):
            return None
        return data


def copy_export_sidecars(transcript_path: str | Path, target_dir: str | Path) -> None:  # pragma: no cover - utilidad
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    source = Path(transcript_path)
    if source.is_file():
        shutil.copy2(source, target_dir / "transcript.json")
        srt = source.with_suffix(".srt")
        if srt.is_file():
            shutil.copy2(srt, target_dir / "transcript.srt")
