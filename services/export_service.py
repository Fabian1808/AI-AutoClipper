"""Servicios de edición, vista previa, regeneración de metadatos y exportación final."""
from __future__ import annotations

import logging
import shutil
import subprocess
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from ai.ollama_client import OllamaClient
from config import (
    PREVIEWS_DIR,
    SUBTITLE_TEMPLATES,
    TEMP_DIR,
    THUMBNAILS_DIR,
    AppSettings,
    get_preset,
)
from core.errors import AutoClipperError, ExportError, JobCancelled, OllamaError, RenderingError
from core.moment_analyzer import collect_words, regenerate_clip_metadata, translate_clip_segments
from core.subtitle_generator import clip_segments_for_editor, format_clip_subtitles_for_editor, parse_editor_subtitles
from core.utils import clamp, read_json, safe_rmtree_contents, slugify, write_json_atomic
from core.video_loader import extract_thumbnail
from core.video_renderer import RenderRequest, RenderResult, render_clip
from database.db import Database, now_iso
from database.models import Clip, Job
from services.job_context import TaskContext
from services.transcription_service import copy_export_sidecars

logger = logging.getLogger(__name__)

FRAMING_CHOICES = ("auto", "rostro", "blur", "centro")
TITLE_SOURCE_CHOICES = ("video", "clip", "both")


def _load_transcript(job: Job) -> dict:
    if not job.transcript_path or not Path(job.transcript_path).is_file():
        raise AutoClipperError("No se encontró la transcripción del trabajo. Vuelve a analizar el video.")
    try:
        return read_json(job.transcript_path)
    except Exception as exc:
        raise AutoClipperError(f"No se pudo leer la transcripción: {exc}") from exc


def _snap_editor_bounds(
    transcript: dict, start: float, end: float, video_duration: float, min_duration: float = 3.0
) -> tuple[float, float]:
    """Evita cortar palabras al editar manualmente los tiempos."""
    start = clamp(float(start), 0.0, video_duration)
    end = clamp(float(end), 0.0, video_duration)
    if end <= start:
        raise AutoClipperError("El fin del clip debe ser mayor que el inicio.")
    words = collect_words(transcript, video_duration)
    new_start, new_end = start, end
    for word in words:
        if word["start"] < new_start < word["end"] - 0.02:
            new_start = word["start"]
        if word["start"] + 0.02 < new_end < word["end"]:
            new_end = word["end"]
    new_start = round(max(0.0, new_start), 3)
    new_end = round(min(video_duration, new_end), 3)
    if new_end - new_start < min_duration:
        raise AutoClipperError(
            f"El clip quedaría demasiado corto ({new_end - new_start:.1f}s) tras ajustarlo a palabras completas."
        )
    return new_start, new_end


def update_clip_editor(
    db: Database,
    clip_id: str,
    *,
    title: str,
    start: float,
    end: float,
    template: str,
    framing_mode: str,
    zoom: bool,
    remove_silences: bool,
    words_per_caption: int,
    show_title: bool | None = None,
    title_source: str | None = None,
    video_title: str | None = None,
) -> Clip:
    clip = db.get_clip(clip_id)
    if not clip:
        raise AutoClipperError("El clip ya no existe.")
    job = db.get_job(clip.job_id)
    if not job:
        raise AutoClipperError("El trabajo del clip ya no existe.")
    if clip.status == "exported" or (clip.output_path and Path(clip.output_path).exists() and clip.status == "exported"):
        raise AutoClipperError(
            "Este clip ya está exportado. Elimina su exportación en la pestaña «Exportaciones» antes de editarlo."
        )
    title = " ".join((title or "").split()).strip().strip('"')
    if not title:
        raise AutoClipperError("El título no puede estar vacío.")
    if len(title) > 100:
        raise AutoClipperError("El título no puede superar los 100 caracteres.")
    if template not in SUBTITLE_TEMPLATES:
        raise AutoClipperError("Plantilla de subtítulos desconocida.")
    if framing_mode not in FRAMING_CHOICES:
        raise AutoClipperError("Modo de encuadre desconocido.")
    resolved_show_title = clip.show_title if show_title is None else bool(show_title)
    resolved_title_source = clip.title_source if title_source is None else str(title_source).strip().lower()
    if resolved_title_source not in TITLE_SOURCE_CHOICES:
        raise AutoClipperError("Origen del título en pantalla desconocido.")
    if video_title is not None:
        clean_video_title = " ".join(str(video_title).split()).strip().strip('"')[:80]
        if clean_video_title != job.video_title:
            db.update_job(job.id, video_title=clean_video_title)
    words_per_caption = int(clamp(int(words_per_caption), 2, 8))
    transcript = _load_transcript(job)
    new_start, new_end = _snap_editor_bounds(transcript, float(start), float(end), job.duration_seconds)
    if new_end - new_start > job.max_duration + 0.51:
        raise AutoClipperError(
            f"El clip editado dura {new_end - new_start:.1f}s y supera el máximo configurado ({job.max_duration:.0f}s)."
        )
    updated = db.update_clip(
        clip.id,
        title=title,
        start=new_start,
        end=new_end,
        duration=round(new_end - new_start, 3),
        template=template,
        framing_mode=framing_mode,
        zoom=bool(zoom),
        remove_silences=bool(remove_silences),
        words_per_caption=words_per_caption,
        show_title=resolved_show_title,
        title_source=resolved_title_source,
        status="candidate" if clip.status == "failed" else clip.status,
        preview_path=None,
        export_error=None,
    )
    if not updated:
        raise AutoClipperError("No se pudo guardar el clip.")
    return updated


def render_preview(db: Database, job_id: str, clip_id: str) -> RenderResult:
    clip = db.get_clip(clip_id)
    job = db.get_job(job_id)
    if not clip or not job or clip.job_id != job_id:
        raise AutoClipperError("El clip seleccionado no pertenece a este trabajo.")
    settings = db.get_settings()
    transcript = _load_transcript(job)
    out_dir = PREVIEWS_DIR / job.id
    out_dir.mkdir(parents=True, exist_ok=True)
    # Nombre único por render para evitar que el navegador muestre una vista previa antigua en caché.
    output_path = out_dir / f"{clip.id}_{int(time.time() * 1000)}.mp4"
    srt_path = output_path.with_suffix(".srt")
    # Los archivos de trabajo (ASS, filtros FFmpeg) van a temp para no ensuciar la carpeta de previews.
    work_dir = TEMP_DIR / job.id / "preview" / clip.id
    req = RenderRequest(
        video_path=job.stored_path,
        output_path=str(output_path),
        work_dir=str(work_dir),
        srt_path=str(srt_path),
        transcript=transcript,
        video_duration=job.duration_seconds,
        source_width=job.width,
        source_height=job.height,
        source_fps=job.fps,
        start=clip.start,
        end=clip.end,
        title=clip.title,
        video_title=job.video_title,
        show_title=clip.show_title,
        title_source=clip.title_source,
        title_color=settings.title_color,
        title_position=settings.title_position,
        title_fade=settings.title_fade,
        progress_bar=settings.progress_bar,
        watermark_path=settings.watermark_path,
        bg_music_path=settings.bg_music_path,
        bg_music_volume=settings.bg_music_volume,
        subtitle_overrides=clip.subtitle_overrides,
        keywords=clip.keywords,
        template=clip.template,
        framing_mode=clip.framing_mode,
        zoom=clip.zoom,
        remove_silences=clip.remove_silences,
        words_per_caption=clip.words_per_caption,
        quality="rapida",
        encoder_preference=settings.export_encoder,
        preview=True,
        silence_min_duration=settings.silence_min_duration,
        face_sample_fps=settings.face_sample_fps,
    )
    result = render_clip(req)
    if clip.status != "exported":
        db.update_clip(clip.id, preview_path=result.output_path, status="candidate", export_error=None)
    else:
        db.update_clip(clip.id, preview_path=result.output_path)
    # Limpiar vistas previas anteriores del mismo clip (solo dentro de la carpeta de previews del trabajo).
    # Se conservan el MP4 y el SRT recién generados; nunca se borra la salida actual.
    keep = {Path(result.output_path).resolve(), Path(result.srt_path).resolve()}
    for old in out_dir.glob(f"{clip.id}_*"):
        if old.suffix in {".mp4", ".srt"} and old.resolve() not in keep:
            old.unlink(missing_ok=True)
    return result


def regenerate_metadata_for_clip(db: Database, clip_id: str) -> Clip:
    clip = db.get_clip(clip_id)
    if not clip:
        raise AutoClipperError("El clip ya no existe.")
    job = db.get_job(clip.job_id)
    if not job:
        raise AutoClipperError("El trabajo del clip ya no existe.")
    if clip.status == "exported":
        raise AutoClipperError(
            "Este clip ya está exportado. Elimina su exportación antes de regenerar sus metadatos."
        )
    transcript = _load_transcript(job)
    settings = db.get_settings()
    client = OllamaClient(
        settings.ollama_url,
        job.ollama_model,
        timeout=settings.ollama_timeout,
        temperature=settings.ollama_temperature,
        num_ctx=settings.ollama_num_ctx,
        max_retries=2,
    )
    try:
        available, message = client.check_model_available()
        if not available:
            raise AutoClipperError(f"No se puede regenerar con Ollama: {message}")
        try:
            metadata = regenerate_clip_metadata(
                client,
                transcript=transcript,
                clip_start=clip.start,
                clip_end=clip.end,
                current_title=clip.title,
                preset_key=job.preset,
                audio_language=job.language if job.language != "auto" else (job.detected_language or "es"),
                video_duration=job.duration_seconds,
                video_title=job.video_title,
                metadata_language=settings.metadata_language,
            )
        except OllamaError as exc:
            raise AutoClipperError(f"Ollama no pudo regenerar los metadatos: {exc}") from exc
    finally:
        client.close()
    updated = db.update_clip(
        clip.id,
        title=metadata.title,
        description=metadata.description,
        hook=metadata.hook,
        keywords=metadata.keywords,
        preview_path=None,
        export_error=None,
    )
    if not updated:
        raise AutoClipperError("No se pudieron guardar los metadatos regenerados.")
    return updated


def _export_filename(clip: Clip) -> str:
    return f"{clip.idx + 1:02d}_{slugify(clip.title, 44)}_{clip.id[:6]}.mp4"


def run_export(db: Database, ctx: TaskContext, clip_ids: list[str] | None = None) -> None:
    job = db.get_job(ctx.job_id)
    if not job:
        logger.error("Trabajo %s no encontrado para exportar", ctx.job_id)
        return
    settings = db.get_settings()
    all_clips = db.get_clips(job.id)
    if clip_ids:
        wanted = set(clip_ids)
        selected = [clip for clip in all_clips if clip.id in wanted]
    else:
        selected = [clip for clip in all_clips if clip.selected]
    if not selected:
        raise ExportError("No hay clips seleccionados para exportar.")
    if ctx.cancel_check():
        raise JobCancelled("Exportación cancelada por el usuario")
    transcript = _load_transcript(job)

    started = time.perf_counter()
    export_root = settings.resolved_export_dir() / job.id
    export_root.mkdir(parents=True, exist_ok=True)
    ctx.progress(
        1.0,
        "Preparando exportación",
        f"Exportando {len(selected)} clip(s) a {export_root}…",
        status="exporting",
        error=None,
        cancel_requested=False,
        completed_at=None,
        export_dir=str(export_root),
    )
    exported: list[Clip] = []
    actual_durations: dict[str, float] = {}
    failures: list[str] = []
    total = len(selected)

    for index, clip_snapshot in enumerate(selected):
        if ctx.cancel_check():
            raise JobCancelled("Exportación cancelada por el usuario")
        clip = db.get_clip(clip_snapshot.id) or clip_snapshot
        base_percent = 1.0 + (index / total) * 98.0

        def clip_progress(fraction: float, message: str, _index: int = index, _clip: Clip = clip, _base: float = base_percent) -> None:
            overall = _base + (fraction * 98.0 / total)
            ctx.progress(
                overall,
                f"Renderizando clip {_index + 1}/{total}",
                f"{_clip.title[:60]} · {message}",
                status="exporting",
            )

        filename = _export_filename(clip)
        output_path = export_root / filename
        srt_path = output_path.with_suffix(".srt")
        work_dir = TEMP_DIR / job.id / "export" / clip.id
        work_dir.mkdir(parents=True, exist_ok=True)
        req = RenderRequest(
            video_path=job.stored_path,
            output_path=str(output_path),
            work_dir=str(work_dir),
            srt_path=str(srt_path),
            transcript=transcript,
            video_duration=job.duration_seconds,
            source_width=job.width,
            source_height=job.height,
            source_fps=job.fps,
            start=clip.start,
            end=clip.end,
            title=clip.title,
            video_title=job.video_title,
            show_title=clip.show_title,
            title_source=clip.title_source,
            title_color=settings.title_color,
            title_position=settings.title_position,
            title_fade=settings.title_fade,
            progress_bar=settings.progress_bar,
            watermark_path=settings.watermark_path,
            bg_music_path=settings.bg_music_path,
            bg_music_volume=settings.bg_music_volume,
            subtitle_overrides=clip.subtitle_overrides,
            keywords=clip.keywords,
            template=clip.template,
            framing_mode=clip.framing_mode,
            zoom=clip.zoom,
            remove_silences=clip.remove_silences,
            words_per_caption=clip.words_per_caption,
            quality=job.output_quality,
            encoder_preference=settings.export_encoder,
            preview=False,
            silence_min_duration=settings.silence_min_duration,
            face_sample_fps=settings.face_sample_fps,
        )
        clip_progress(0.0, "Iniciando renderizado…")
        try:
            result = render_clip(req, progress_cb=clip_progress, cancel_check=ctx.cancel_check)
        except JobCancelled:
            raise
        except AutoClipperError as exc:
            logger.warning("Clip %s falló al exportar: %s", clip.id, exc)
            failures.append(f"{clip.title[:40]}: {exc}")
            update_fields: dict = {"export_error": str(exc)[:900]}
            if clip.status != "exported" or not clip.output_path:
                update_fields["status"] = "failed"
            db.update_clip(clip.id, **update_fields)
            continue
        except Exception as exc:  # error inesperado en un clip: no tumbar los demás
            logger.exception("Error inesperado exportando clip %s", clip.id)
            failures.append(f"{clip.title[:40]}: error interno {type(exc).__name__}")
            db.update_clip(clip.id, export_error=f"Error interno: {type(exc).__name__}: {exc}"[:900], status="failed" if clip.status != "exported" else "exported")
            continue

        # La miniatura se guarda en storage/thumbnails (siempre servible por la UI); la copia de
        # metadatos y el MP4/SRT quedan en la carpeta de exportación del trabajo.
        thumb_path = THUMBNAILS_DIR / f"export_{job.id}_{clip.id}.jpg"
        thumbnail = extract_thumbnail(
            output_path, thumb_path, at_seconds=min(1.2, max(0.2, result.actual_duration * 0.2))
        )
        metadata = {
            "title": clip.title,
            "video_title": job.video_title,
            "show_title": clip.show_title,
            "title_source": clip.title_source,
            "description": clip.description,
            "hook": clip.hook,
            "summary": clip.summary,
            "category": clip.category,
            "keywords": clip.keywords,
            "scores": clip.scores,
            "composite_score": clip.composite_score,
            "source_video": job.filename,
            "source_start": clip.start,
            "source_end": clip.end,
            "output_duration": result.actual_duration,
            "planned_duration": result.planned_duration,
            "removed_silence_seconds": result.removed_silence_seconds,
            "template": clip.template,
            "framing_mode": clip.framing_mode,
            "framing_used": result.framing_used,
            "zoom": clip.zoom,
            "remove_silences": clip.remove_silences,
            "encoder": result.encoder,
            "preset": job.preset,
            "ollama_model": job.ollama_model,
            "analysis_engine": job.analysis_engine,
            "exported_at": now_iso(),
            "files": {
                "video": output_path.name,
                "subtitles_srt": srt_path.name,
                "thumbnail": thumbnail.name if thumbnail else None,
                "metadata": f"{output_path.stem}.metadata.json",
            },
            "render_notes": result.notes,
        }
        write_json_atomic(export_root / f"{output_path.stem}.metadata.json", metadata)
        updated = db.update_clip(
            clip.id,
            status="exported",
            output_path=str(output_path.resolve()),
            srt_path=str(srt_path.resolve()),
            thumbnail_path=str(thumbnail.resolve()) if thumbnail else None,
            export_error=None,
        )
        if updated:
            exported.append(updated)
            actual_durations[updated.id] = result.actual_duration
        clip_progress(1.0, "Clip exportado.")
        logger.info("Clip exportado id=%s -> %s (%.2fs, %s)", clip.id, output_path, result.actual_duration, result.encoder)

    elapsed = time.perf_counter() - started
    if not exported:
        detail = "; ".join(failures[:2]) or "sin detalle"
        raise ExportError(f"No se pudo exportar ningún clip. {detail[:600]}")

    timings = dict(job.timings or {})
    timings["export"] = round(elapsed, 2)
    message = f"{len(exported)}/{total} clip(s) exportado(s) en {export_root}."
    if failures:
        message += f" {len(failures)} falló: " + "; ".join(failures)[:400]
    manifest = {
        "job_id": job.id,
        "source_video": job.filename,
        "video_title": job.video_title,
        "preset": job.preset,
        "exported_at": now_iso(),
        "export_dir": str(export_root),
        "clips": [
            {
                "id": clip.id,
                "title": clip.title,
                "video_title": job.video_title,
                "show_title": clip.show_title,
                "title_source": clip.title_source,
                "description": clip.description,
                "file": Path(clip.output_path).name if clip.output_path else None,
                "subtitles": Path(clip.srt_path).name if clip.srt_path else None,
                "duration": actual_durations.get(clip.id, clip.duration),
                "source_duration": clip.duration,
            }
            for clip in exported
            if clip.output_path
        ],
        "failures": failures,
    }
    manifest_path = export_root / "manifest.json"
    write_json_atomic(manifest_path, manifest)
    if job.transcript_path and Path(job.transcript_path).is_file():
        try:
            copy_export_sidecars(job.transcript_path, export_root)
        except OSError:
            logger.warning("No se pudieron copiar los sidecars de transcripción para job=%s", job.id, exc_info=True)
    db.update_job(
        job.id,
        status="completed",
        progress=100.0,
        phase="Exportación completada" if not failures else "Exportación completada con incidencias",
        message=message,
        error=None,
        cancel_requested=False,
        completed_at=now_iso(),
        export_dir=str(export_root),
        timings=timings,
    )
    logger.info("Exportación job=%s terminada: %d/%d clips en %.1fs", job.id, len(exported), total, elapsed)


def delete_export(db: Database, clip_id: str) -> Clip:
    clip = db.get_clip(clip_id)
    if not clip:
        raise AutoClipperError("El clip ya no existe.")
    if not clip.output_path:
        raise AutoClipperError("Este clip no tiene una exportación que eliminar.")
    job = db.get_job(clip.job_id)
    if job and job.status in {"export_queued", "exporting"}:
        raise AutoClipperError("Hay una exportación en curso; espera a que termine o cancélala antes de eliminar archivos.")
    output_path = Path(clip.output_path)
    export_dir = output_path.parent
    # Borrado seguro: solo archivos generados dentro de la carpeta de exportación del clip
    # y la miniatura propia del clip dentro de storage/thumbnails.
    if export_dir.name != clip.job_id or not output_path.name.lower().endswith(".mp4"):
        raise AutoClipperError("La ruta de exportación no tiene el formato esperado; no se eliminó nada.")
    thumbnail_path = THUMBNAILS_DIR / f"export_{clip.job_id}_{clip.id}.jpg"
    for path in (
        output_path,
        Path(clip.srt_path) if clip.srt_path else output_path.with_suffix(".srt"),
        thumbnail_path,
        output_path.with_suffix(".metadata.json"),
    ):
        try:
            if path.is_file():
                path.unlink()
        except OSError as exc:
            logger.warning("No se pudo borrar %s: %s", path, exc)
    updated = db.update_clip(
        clip.id,
        status="candidate",
        output_path=None,
        srt_path=None,
        thumbnail_path=None,
        export_error=None,
    )
    if not updated:
        raise AutoClipperError("No se pudo actualizar el clip tras eliminar la exportación.")
    # Si el proyecto estaba completado y ya no queda ningún clip exportado, vuelve a
    # «listo para revisar» para que el usuario pueda editar y exportar de nuevo.
    if job and job.status == "completed":
        remaining = [c for c in db.get_clips(job.id) if c.status == "exported" and c.output_path]
        if not remaining:
            db.update_job(
                job.id,
                status="awaiting_review",
                phase="Listo para revisar",
                message="La exportación se eliminó; los clips vuelven a estar disponibles para editar y exportar.",
                completed_at=None,
            )
    return updated


def load_clip_subtitles_text(db: Database, clip_id: str) -> str:
    clip = db.get_clip(clip_id)
    if not clip:
        raise AutoClipperError("El clip ya no existe.")
    job = db.get_job(clip.job_id)
    if not job:
        raise AutoClipperError("El trabajo del clip ya no existe.")
    transcript = _load_transcript(job)
    return format_clip_subtitles_for_editor(transcript, clip.start, clip.end, clip.subtitle_overrides)


def save_clip_subtitle_overrides(db: Database, clip_id: str, editor_text: str) -> Clip:
    clip = db.get_clip(clip_id)
    if not clip:
        raise AutoClipperError("El clip ya no existe.")
    if clip.status == "exported":
        raise AutoClipperError("Este clip ya está exportado. Elimina su exportación antes de editar sus subtítulos.")
    overrides = parse_editor_subtitles(editor_text)
    updated = db.update_clip(clip.id, subtitle_overrides=overrides, preview_path=None)
    if not updated:
        raise AutoClipperError("No se pudieron guardar los subtítulos editados.")
    return updated


def reset_clip_subtitle_overrides(db: Database, clip_id: str) -> tuple[Clip, str]:
    clip = db.get_clip(clip_id)
    if not clip:
        raise AutoClipperError("El clip ya no existe.")
    if clip.status == "exported":
        raise AutoClipperError("Este clip ya está exportado. Elimina su exportación antes de restaurar subtítulos.")
    job = db.get_job(clip.job_id)
    if not job:
        raise AutoClipperError("El trabajo del clip ya no existe.")
    updated = db.update_clip(clip.id, subtitle_overrides={}, preview_path=None)
    if not updated:
        raise AutoClipperError("No se pudieron restaurar los subtítulos.")
    transcript = _load_transcript(job)
    return updated, format_clip_subtitles_for_editor(transcript, updated.start, updated.end, {})


def translate_clip_subtitles_with_ollama(db: Database, clip_id: str, target_language: str) -> tuple[Clip, str]:
    clip = db.get_clip(clip_id)
    if not clip:
        raise AutoClipperError("El clip ya no existe.")
    if clip.status == "exported":
        raise AutoClipperError("Este clip ya está exportado. Elimina su exportación antes de traducir sus subtítulos.")
    job = db.get_job(clip.job_id)
    if not job:
        raise AutoClipperError("El trabajo del clip ya no existe.")
    transcript = _load_transcript(job)
    segments = clip_segments_for_editor(transcript, clip.start, clip.end, {})
    if not segments:
        raise AutoClipperError("No hay texto transcrito en este clip para traducir.")
    settings = db.get_settings()
    client = OllamaClient(
        settings.ollama_url,
        job.ollama_model,
        timeout=settings.ollama_timeout,
        temperature=0.2,
        num_ctx=settings.ollama_num_ctx,
        max_retries=2,
    )
    try:
        available, message = client.check_model_available()
        if not available:
            raise AutoClipperError(f"No se puede traducir con Ollama: {message}")
        try:
            translated = translate_clip_segments(client, segments=segments, target_language=target_language)
        except OllamaError as exc:
            raise AutoClipperError(f"Ollama no pudo traducir los subtítulos: {exc}") from exc
    finally:
        client.close()
    merged = dict(clip.subtitle_overrides or {})
    merged.update(translated)
    updated = db.update_clip(clip.id, subtitle_overrides=merged, preview_path=None)
    if not updated:
        raise AutoClipperError("No se pudieron guardar los subtítulos traducidos.")
    return updated, format_clip_subtitles_for_editor(transcript, updated.start, updated.end, merged)


def create_manual_clip(
    db: Database,
    job_id: str,
    *,
    start: float,
    end: float,
    title: str,
    template: str | None = None,
    framing_mode: str | None = None,
    zoom: bool | None = None,
    remove_silences: bool | None = None,
    words_per_caption: int | None = None,
) -> Clip:
    """Crea un clip candidato manual sin depender de Ollama, ajustando los bordes a palabras."""
    job = db.get_job(job_id)
    if not job:
        raise AutoClipperError("El proyecto no existe.")
    transcript = _load_transcript(job)
    preset = get_preset(job.preset)
    clean_title = " ".join((title or "").split()).strip().strip('"')
    if not clean_title:
        raise AutoClipperError("Indica un título para el clip manual.")
    if len(clean_title) > 100:
        raise AutoClipperError("El título no puede superar los 100 caracteres.")
    new_start, new_end = _snap_editor_bounds(transcript, float(start), float(end), job.duration_seconds)
    if new_end - new_start > max(job.max_duration, 180.0):
        raise AutoClipperError(f"El clip manual dura {new_end - new_start:.1f}s (máximo permitido: {max(job.max_duration, 180.0):.0f}s).")
    existing = db.get_clips(job.id)
    next_idx = max((c.idx for c in existing), default=-1) + 1
    chosen_template = template if (template in SUBTITLE_TEMPLATES) else preset.template
    chosen_framing = framing_mode if (framing_mode in FRAMING_CHOICES) else preset.framing
    chosen_words = int(clamp(int(words_per_caption if words_per_caption is not None else preset.words_per_caption), 2, 8))
    clip = Clip(
        id=uuid.uuid4().hex[:12],
        job_id=job.id,
        idx=next_idx,
        start=new_start,
        end=new_end,
        duration=round(new_end - new_start, 3),
        title=clean_title,
        description=f"{clean_title}",
        category="manual",
        keywords=[],
        scores={},
        composite_score=0.0,
        selected=True,
        show_title=True,
        title_source="video",
        template=chosen_template,
        framing_mode=chosen_framing,
        zoom=bool(preset.zoom if zoom is None else zoom),
        remove_silences=bool(preset.remove_silences if remove_silences is None else remove_silences),
        words_per_caption=chosen_words,
        status="candidate",
    )
    return db.insert_clip(clip)


def build_export_zip(db: Database, job_id: str) -> Path:
    """Empaqueta todos los clips exportados, SRT, miniaturas, metadatos y transcripción en un ZIP."""
    job = db.get_job(job_id)
    if not job:
        raise AutoClipperError("El proyecto no existe.")
    exported = [c for c in db.get_clips(job.id) if c.status == "exported" and c.output_path and Path(c.output_path).is_file()]
    if not exported:
        raise AutoClipperError("No hay clips exportados en este proyecto para empaquetar en ZIP.")
    export_root = Path(exported[0].output_path).parent
    zip_path = export_root / f"{slugify(job.video_title or Path(job.filename).stem, 40)}_{job.id[:6]}_clips.zip"
    added: set[str] = set()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for clip in exported:
            mp4 = Path(clip.output_path)
            candidates = [
                mp4,
                Path(clip.srt_path) if clip.srt_path else mp4.with_suffix(".srt"),
                mp4.with_suffix(".metadata.json"),
            ]
            if clip.thumbnail_path:
                candidates.append(Path(clip.thumbnail_path))
            for item in candidates:
                if item.is_file() and item.name not in added:
                    zf.write(item, arcname=item.name)
                    added.add(item.name)
        manifest = export_root / "manifest.json"
        if manifest.is_file() and manifest.name not in added:
            zf.write(manifest, arcname=manifest.name)
            added.add(manifest.name)
        if job.transcript_path:
            base = Path(job.transcript_path)
            for sidecar in (base.with_suffix(".srt"), base.with_suffix(".txt"), base):
                if sidecar.is_file() and sidecar.name not in added:
                    zf.write(sidecar, arcname=sidecar.name)
                    added.add(sidecar.name)
    return zip_path


def open_in_file_manager(path: str | Path) -> tuple[bool, str]:
    target = Path(path)
    if target.is_file():
        target = target.parent
    if not target.exists():
        return False, f"La carpeta no existe: {target}"
    opener = shutil.which("xdg-open")
    if not opener:
        return False, f"No se encontró `xdg-open`. Abre manualmente: {target}"
    try:
        subprocess.Popen(
            [opener, str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )
        return True, f"Abriendo {target} en el gestor de archivos…"
    except Exception as exc:
        return False, f"No se pudo abrir la carpeta ({exc}). Ruta: {target}"
