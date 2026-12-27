"""Pipeline de análisis: escenas → audio/transcripción → selección IA → candidatos."""
from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone

from ai.clip_ranker import RankOptions, SelectedCandidate, heuristic_analysis
from ai.ollama_client import OllamaClient
from config import CACHE_DIR, PREVIEWS_DIR, TEMP_DIR, get_preset
from core.errors import AnalysisError, JobCancelled, OllamaError
from core.moment_analyzer import AnalysisOutcome, MomentAnalyzer, collect_words, generate_video_title
from core.scene_detector import detect_scenes
from core.utils import read_json, safe_rmtree_contents, write_json_atomic
from core.video_loader import derive_video_title
from database.db import Database
from database.models import Clip
from services.job_context import TaskContext
from services.transcription_service import TranscriptionService

logger = logging.getLogger(__name__)


def _load_or_detect_scenes(job, ctx: TaskContext) -> tuple[list[dict], list[float], float, str]:
    started = time.perf_counter()
    if not job.use_scene_detection:
        return [], [], 0.0, "desactivada"
    cache_dir = CACHE_DIR / job.video_hash
    cache_path = cache_dir / "scenes.json"
    if cache_path.is_file():
        try:
            data = read_json(cache_path)
            if data.get("scenes") is not None and abs(float(data.get("duration", 0.0)) - job.duration_seconds) <= 1.5:
                ctx.progress(12.0, "Escenas en caché", "Reutilizando escenas detectadas previamente.", status="analyzing")
                return list(data.get("scenes") or []), list(data.get("cuts") or []), 0.0, "cache"
        except Exception:
            logger.warning("Caché de escenas ilegible en %s", cache_path)

    def scene_progress(fraction: float, message: str) -> None:
        ctx.progress(2.0 + 10.0 * fraction, "Detectando escenas", message, status="analyzing")

    result = detect_scenes(
        job.stored_path,
        duration=job.duration_seconds,
        fps=job.fps,
        progress_cb=scene_progress,
    )
    elapsed = time.perf_counter() - started
    if result.scenes:
        try:
            write_json_atomic(
                cache_path,
                {"scenes": result.scenes, "cuts": result.cuts, "duration": job.duration_seconds, "threshold": 27.0},
            )
        except OSError:
            logger.warning("No se pudo guardar la caché de escenas", exc_info=True)
    return result.scenes, result.cuts, elapsed, result.note or "pyscenedetect"


def run_analysis(db: Database, ctx: TaskContext) -> None:
    job = db.get_job(ctx.job_id)
    if not job:
        logger.error("Trabajo %s no encontrado para analizar", ctx.job_id)
        return
    started = time.perf_counter()
    timings: dict[str, float] = dict(job.timings or {})
    temp_dir = TEMP_DIR / job.id
    temp_dir.mkdir(parents=True, exist_ok=True)
    settings = db.get_settings()
    preset = get_preset(job.preset)

    db.update_job(
        job.id,
        status="analyzing",
        progress=1.0,
        phase="Iniciando análisis",
        message="Preparando el pipeline de análisis…",
        error=None,
        cancel_requested=False,
        completed_at=None,
        analysis_engine=None,
    )
    ctx.progress(2.0, "Preparando análisis", "Validando archivos y configuración…", status="analyzing")

    if ctx.cancel_check():
        raise JobCancelled("Trabajo cancelado por el usuario")

    # ------------------------------------------------------------ FASE: escenas
    scenes, cuts, scene_seconds, scene_note = _load_or_detect_scenes(job, ctx)
    timings["scene_detection"] = round(scene_seconds, 2)
    if ctx.cancel_check():
        raise JobCancelled("Trabajo cancelado por el usuario")

    # ----------------------------------------------- FASE: audio y transcripción
    if scene_note not in {"cache", "desactivada"}:
        message = "Escenas detectadas. Extrayendo audio y transcribiendo…" if scenes else "Extrayendo audio y transcribiendo…"
    else:
        message = "Extrayendo audio y transcribiendo…"
    ctx.progress(12.0, "Extrayendo audio", message, status="analyzing")
    transcription_started = time.perf_counter()

    def transcription_progress(fraction: float, msg: str) -> None:
        phase = "Extrayendo audio" if fraction < 0.08 else "Transcribiendo"
        ctx.progress(12.0 + 43.0 * fraction, phase, msg, status="analyzing")

    tr_service = TranscriptionService(db)
    try:
        tr_result = tr_service.transcribe_job(job, ctx, transcription_progress)
    except JobCancelled:
        raise
    timings["transcription"] = round(time.perf_counter() - transcription_started, 2)
    transcript = tr_result.transcript
    detected_language = str(transcript.get("language") or "es")
    ctx.progress(
        56.0, "Transcripción lista",
        f"Idioma detectado: {detected_language} ({float(transcript.get('language_probability') or 0):.0%}). "
        f"Analizando momentos con {job.ollama_model}…",
        status="analyzing",
    )
    if ctx.cancel_check():
        raise JobCancelled("Trabajo cancelado por el usuario")

    # ------------------------------------------------ FASE: análisis inteligente
    ai_started = time.perf_counter()
    model_available = False
    availability_message = ""
    client = OllamaClient(
        settings.ollama_url,
        job.ollama_model,
        timeout=settings.ollama_timeout,
        temperature=settings.ollama_temperature,
        num_ctx=settings.ollama_num_ctx,
        max_retries=2,
    )
    outcome: AnalysisOutcome | None = None
    try:
        model_available, availability_message = client.check_model_available()
        resolved_video_title = (job.video_title or "").strip() or derive_video_title(job.filename)
        if not resolved_video_title and model_available:
            ctx.progress(57.0, "Generando título del video", "Resumiendo el tema general del video original…", status="analyzing")
            try:
                resolved_video_title = generate_video_title(
                    client,
                    transcript=transcript,
                    video_duration=job.duration_seconds,
                    audio_language=job.language if job.language != "auto" else detected_language,
                    filename=job.filename,
                    metadata_language=settings.metadata_language,
                    cancel_check=ctx.cancel_check,
                )
            except JobCancelled:
                raise
            except Exception as exc:
                logger.warning("No se pudo generar el título general del video con Ollama: %s", exc)
        if resolved_video_title and resolved_video_title != job.video_title:
            db.update_job(job.id, video_title=resolved_video_title)
            job = job.model_copy(update={"video_title": resolved_video_title})

        if model_available:
            analyzer = MomentAnalyzer(client, allow_fallback=bool(settings.allow_heuristic_fallback))

            def ai_progress(fraction: float, msg: str) -> None:
                ctx.progress(56.0 + 36.0 * fraction, "Análisis inteligente", msg, status="analyzing")

            try:
                outcome = analyzer.analyze(
                    transcript,
                    preset=preset,
                    video_duration=job.duration_seconds,
                    min_duration=job.min_duration,
                    max_duration=job.max_duration,
                    clip_count=job.clip_count,
                    scene_cuts=cuts,
                    audio_language=job.language if job.language != "auto" else detected_language,
                    video_title=resolved_video_title,
                    metadata_language=settings.metadata_language,
                    progress_cb=ai_progress,
                    cancel_check=ctx.cancel_check,
                )
            except OllamaError as exc:
                if not settings.allow_heuristic_fallback:
                    if isinstance(exc, AnalysisError):
                        raise
                    raise AnalysisError(f"No se pudo completar el análisis con Ollama: {exc}") from exc
                logger.warning("Ollama falló (%s); se activa el fallback heurístico permitido.", exc)
                availability_message = str(exc)
                model_available = False
        if outcome is None:
            if not settings.allow_heuristic_fallback:
                raise AnalysisError(
                    f"No se puede usar el modelo de Ollama: {availability_message or 'modelo no disponible'}. "
                    "Revisa Configuración o instala el modelo con `ollama pull`."
                )
            ctx.progress(
                64.0, "Selección heurística de emergencia",
                "Ollama no está disponible; usando el modo heurístico habilitado explícitamente.",
                status="analyzing",
            )
            options = RankOptions(
                video_duration=job.duration_seconds,
                min_duration=job.min_duration,
                max_duration=job.max_duration,
                clip_count=job.clip_count,
                preset=preset,
                segments=transcript.get("segments", []) or [],
                scene_cuts=cuts,
                words=collect_words(transcript, job.duration_seconds),
            )
            selected, diagnostics = heuristic_analysis(transcript.get("segments", []) or [], options)
            diagnostics["fallback_reason"] = availability_message or "Ollama no disponible"
            outcome = AnalysisOutcome(selected, "heuristic_fallback", diagnostics, [availability_message or "Ollama no disponible"])
            if not selected:
                raise AnalysisError(
                    "No hay momentos aprovechables con los criterios actuales y el modo heurístico de emergencia "
                    "tampoco encontró candidatos válidos. Prueba ajustar la duración."
                )
    finally:
        client.close()
    timings["ai_analysis"] = round(time.perf_counter() - ai_started, 2)
    if ctx.cancel_check():
        raise JobCancelled("Trabajo cancelado por el usuario")

    # --------------------------------------------------- FASE: guardar candidatos
    ctx.progress(94.0, "Guardando candidatos", f"Guardando {len(outcome.candidates)} clip(s) candidato(s)…", status="analyzing")
    preview_dir = PREVIEWS_DIR / job.id
    safe_rmtree_contents(preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)

    clips: list[Clip] = []
    for index, candidate in enumerate(outcome.candidates):
        clips.append(
            Clip(
                id=uuid.uuid4().hex[:12],
                job_id=job.id,
                idx=index,
                start=round(candidate.start, 3),
                end=round(candidate.end, 3),
                duration=round(candidate.end - candidate.start, 3),
                title=candidate.title,
                description=candidate.description,
                hook=candidate.hook,
                summary=candidate.summary,
                category=candidate.category,
                keywords=candidate.keywords,
                scores=candidate.scores,
                composite_score=candidate.composite_score,
                selected=True,
                show_title=True,
                title_source="video",
                template=preset.template,
                framing_mode=preset.framing,
                zoom=bool(preset.zoom),
                remove_silences=bool(preset.remove_silences),
                words_per_caption=int(preset.words_per_caption),
                status="candidate",
            )
        )

    analysis_payload = {
        "job_id": job.id,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine": outcome.engine,
        "preset": preset.key,
        "model": job.ollama_model,
        "video_duration": job.duration_seconds,
        "language": detected_language,
        "options": {
            "min_duration": job.min_duration,
            "max_duration": job.max_duration,
            "clip_count": job.clip_count,
        },
        "diagnostics": outcome.diagnostics,
        "chunk_errors": outcome.chunk_errors,
        "scene_cuts": cuts,
        "scene_count": len(scenes),
        "transcription_cached": tr_result.cached,
        "transcription_device": tr_result.device,
        "candidates": [candidate.model_dump() for candidate in outcome.candidates],
        "total_candidates_received": int(outcome.diagnostics.get("received", 0)),
    }
    analysis_path = temp_dir / "analysis.json"
    write_json_atomic(analysis_path, analysis_payload)
    db.replace_clips(job.id, clips)

    timings["total"] = round(time.perf_counter() - started, 2)
    if outcome.engine.startswith("ollama"):
        message = f"{len(clips)} clip(s) listos para revisar. Ajusta o elige los momentos y pulsa «Renderizar seleccionados»."
        if tr_result.note:
            message += f" {tr_result.note}"
    else:
        reason = str(outcome.diagnostics.get("fallback_reason") or "Ollama no disponible")[:220]
        message = (
            f"⚠ {len(clips)} clip(s) generados con selección HEURÍSTICA de emergencia (sin IA). Motivo: {reason}. "
            "Revisa los momentos con especial atención."
        )
    db.update_job(
        job.id,
        status="awaiting_review",
        progress=100.0,
        phase="Listo para revisar",
        message=message,
        error=None,
        cancel_requested=False,
        analysis_path=str(analysis_path),
        analysis_engine=outcome.engine,
        timings=timings,
    )
    logger.info(
        "Análisis completado job=%s engine=%s clips=%d tiempos=%s",
        job.id, outcome.engine, len(clips), timings,
    )
