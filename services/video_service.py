"""Servicio de importación de video, creación de trabajos y prevención de duplicados."""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import uuid
from pathlib import Path

from config import (
    CACHE_DIR,
    CLIPS_DIR,
    MODELS_DIR,
    PRESETS,
    PREVIEWS_DIR,
    QUALITY_PROFILES,
    TEMP_DIR,
    THUMBNAILS_DIR,
    UPLOADS_DIR,
    AppSettings,
)
from core.errors import AutoClipperError, VideoValidationError
from core.utils import format_bytes, format_seconds
from core.video_loader import (
    VideoInfo,
    derive_video_title,
    extract_thumbnail,
    sha256_file,
    suggested_thumbnail_time,
    validate_video,
)
from database.db import Database
from database.models import Job, JobCreateOptions

logger = logging.getLogger(__name__)


def validate_job_options(options: JobCreateOptions) -> JobCreateOptions:
    if options.preset not in PRESETS:
        raise AutoClipperError(f"Preset desconocido: {options.preset}")
    if options.output_quality not in QUALITY_PROFILES:
        raise AutoClipperError(f"Calidad desconocida: {options.output_quality}")
    if options.min_duration < 5 or options.max_duration > 600:
        raise AutoClipperError("La duración debe estar entre 5 y 600 segundos.")
    if options.min_duration > options.max_duration:
        raise AutoClipperError("La duración mínima no puede ser mayor que la máxima.")
    if not (1 <= options.clip_count <= 12):
        raise AutoClipperError("La cantidad de clips debe estar entre 1 y 12.")
    if not options.ollama_model.strip():
        raise AutoClipperError("Debes seleccionar un modelo de Ollama.")
    if options.language not in {"auto", "es", "en", "pt", "fr", "it", "de"}:
        raise AutoClipperError("Idioma no soportado.")
    return options


def job_signature(options: JobCreateOptions) -> str:
    payload = options.signature_payload()
    packed = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def inspect_video_file(path: str | Path, settings: AppSettings) -> VideoInfo:
    return validate_video(path, max_upload_mb=settings.max_upload_mb)


def create_job(
    db: Database, source_path: str | Path, options: JobCreateOptions, settings: AppSettings
) -> tuple[Job, bool]:
    """Valida el video, copia el original a storage y crea el trabajo.

    Devuelve (job, duplicated). Si ya existe un trabajo activo con el mismo
    archivo (hash SHA-256) y la misma configuración, se devuelve ese trabajo en
    lugar de crear y encolar un duplicado accidental.
    """
    options = validate_job_options(options)
    source_path = Path(source_path)
    info = validate_video(source_path, max_upload_mb=settings.max_upload_mb)
    if not info.has_audio:
        raise VideoValidationError(
            "El video no tiene pista de audio: no se puede transcribir ni generar subtítulos. "
            "Añade una pista de audio y vuelve a intentarlo."
        )
    video_hash = sha256_file(source_path)
    signature = job_signature(options)
    existing = db.find_active_duplicate(video_hash, signature)
    if existing is not None:
        logger.info("Trabajo duplicado evitado: se reutiliza job=%s", existing.id)
        return existing, True

    job_id = uuid.uuid4().hex[:12]
    while db.get_job(job_id):
        job_id = uuid.uuid4().hex[:12]
    upload_dir = UPLOADS_DIR / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored_path = upload_dir / f"original{source_path.suffix.lower()}"
    temp_dir = TEMP_DIR / job_id
    temp_dir.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(source_path, stored_path)
        thumb_at = suggested_thumbnail_time(stored_path, info.duration_seconds)
        thumbnail = extract_thumbnail(stored_path, THUMBNAILS_DIR / f"{job_id}.jpg", at_seconds=thumb_at)
        export_dir = settings.resolved_export_dir() / job_id
        resolved_video_title = " ".join((options.video_title or "").split()).strip()[:80]
        if not resolved_video_title:
            resolved_video_title = derive_video_title(info.filename, info.meta_title)
        job = Job(
            id=job_id,
            video_hash=video_hash,
            signature=signature,
            filename=source_path.name,
            video_title=resolved_video_title,
            stored_path=str(stored_path),
            thumbnail_path=str(thumbnail) if thumbnail else None,
            duration_seconds=info.duration_seconds,
            width=info.width,
            height=info.height,
            fps=info.fps,
            size_bytes=info.size_bytes,
            video_codec=info.video_codec,
            audio_codec=info.audio_codec,
            has_audio=info.has_audio,
            preset=options.preset,
            min_duration=float(options.min_duration),
            max_duration=float(options.max_duration),
            clip_count=int(options.clip_count),
            whisper_model=options.whisper_model,
            ollama_model=options.ollama_model,
            language=options.language,
            output_quality=options.output_quality,
            device=options.device,
            use_scene_detection=bool(options.use_scene_detection),
            export_dir=str(export_dir),
            status="queued",
            progress=0.0,
            phase="En cola",
            message="Esperando turno de procesamiento…",
        )
        created = db.insert_job(job)
        logger.info(
            "Trabajo creado id=%s archivo=%s dur=%.1fs preset=%s clips=%d modelo=%s",
            created.id, created.filename, created.duration_seconds, created.preset, created.clip_count, created.ollama_model,
        )
        return created, False
    except Exception:
        shutil.rmtree(upload_dir, ignore_errors=True)
        (THUMBNAILS_DIR / f"{job_id}.jpg").unlink(missing_ok=True)
        raise


def restart_analysis(db: Database, job_id: str) -> Job:
    """Reinicia el análisis de un trabajo que aún no tiene clips exportados."""
    job = db.get_job(job_id)
    if not job:
        raise AutoClipperError("El trabajo no existe.")
    clips = db.get_clips(job_id)
    if any(clip.status == "exported" or clip.output_path for clip in clips):
        raise AutoClipperError(
            "Este trabajo ya tiene clips exportados. Para regenerar momentos sin perder archivos, crea un nuevo proyecto."
        )
    if job.status in {"queued", "analyzing", "export_queued", "exporting"}:
        raise AutoClipperError("Este trabajo tiene una tarea en curso; espera a que termine o cancélala antes de reintentar.")
    updated = db.update_job(
        job_id,
        status="queued",
        progress=0.0,
        phase="En cola",
        message="Análisis reencolado por el usuario…",
        error=None,
        cancel_requested=False,
        completed_at=None,
        analysis_engine=None,
    )
    if not updated:
        raise AutoClipperError("No se pudo reiniciar el trabajo.")
    return updated


def delete_job_everything(db: Database, job_id: str) -> None:
    """Elimina un trabajo y todos sus archivos internos (uploads, previews, temp, exportaciones)."""
    job = db.get_job(job_id)
    if not job:
        return
    clips = db.get_clips(job_id)
    for clip in clips:
        meta_path = Path(clip.output_path).with_suffix(".metadata.json") if clip.output_path else None
        for path in (clip.output_path, clip.srt_path, clip.thumbnail_path, clip.preview_path, str(meta_path) if meta_path else None):
            if path:
                Path(path).unlink(missing_ok=True)
        if clip.output_path:
            export_dir = Path(clip.output_path).parent
            if export_dir.name == job_id and export_dir.is_dir():
                shutil.rmtree(export_dir, ignore_errors=True)
    if job.export_dir:
        exp_dir = Path(job.export_dir)
        if exp_dir.name == job_id and exp_dir.is_dir():
            shutil.rmtree(exp_dir, ignore_errors=True)
    # Solo se borran directorios propios de la app.
    for directory in (UPLOADS_DIR / job_id, TEMP_DIR / job_id, PREVIEWS_DIR / job_id):
        if directory.exists():
            shutil.rmtree(directory, ignore_errors=True)
    if job.thumbnail_path:
        Path(job.thumbnail_path).unlink(missing_ok=True)
    with db.connect() as conn:
        conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def storage_usage_summary() -> dict[str, int]:
    """Devuelve el tamaño en bytes de cada subcarpeta gestionada en storage/."""
    return {
        "cache": _dir_size_bytes(CACHE_DIR),
        "temp": _dir_size_bytes(TEMP_DIR),
        "previews": _dir_size_bytes(PREVIEWS_DIR),
        "uploads": _dir_size_bytes(UPLOADS_DIR),
        "clips": _dir_size_bytes(CLIPS_DIR),
        "models": _dir_size_bytes(MODELS_DIR),
    }


def cleanup_storage(db: Database, targets: tuple[str, ...] = ("cache", "temp", "previews")) -> tuple[int, list[str]]:
    """Limpia caché, temporales y vistas previas sin tocar proyectos con tareas activas."""
    active_jobs = [j for j in db.list_jobs(limit=500) if j.status in {"queued", "analyzing", "export_queued", "exporting"}]
    active_ids = {j.id for j in active_jobs}
    active_hashes = {j.video_hash for j in active_jobs}
    freed = 0
    skipped: list[str] = []
    mapping = {
        "cache": (CACHE_DIR, active_hashes),
        "temp": (TEMP_DIR, active_ids),
        "previews": (PREVIEWS_DIR, active_ids),
    }
    for name in targets:
        pair = mapping.get(name)
        if not pair:
            continue
        root, protected = pair
        if not root.is_dir():
            continue
        for entry in list(root.iterdir()):
            if entry.name == ".gitkeep":
                continue
            if entry.name in protected:
                skipped.append(f"{name}/{entry.name}")
                continue
            try:
                size = _dir_size_bytes(entry) if entry.is_dir() else entry.stat().st_size
                if entry.is_dir():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
                freed += size
            except OSError:
                skipped.append(f"{name}/{entry.name}")
    return freed, skipped


def download_video_from_url(url: str, *, timeout: int = 900) -> tuple[Path, str]:
    """Descarga un video remoto con `yt-dlp` y devuelve (ruta_mp4, titulo_real)."""
    import subprocess

    clean_url = (url or "").strip()
    if not clean_url.startswith(("http://", "https://")):
        raise AutoClipperError("La URL debe empezar por http:// o https://.")
    ytdlp = shutil.which("yt-dlp")
    if not ytdlp:
        raise AutoClipperError("`yt-dlp` no está instalado en el sistema. Instálalo para importar videos por URL.")

    target_dir = TEMP_DIR / "downloads" / uuid.uuid4().hex[:10]
    target_dir.mkdir(parents=True, exist_ok=True)
    title = ""
    try:
        meta = subprocess.run(
            [ytdlp, "--no-playlist", "--no-warnings", "--print", "%(title)s", "--", clean_url],
            capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
        )
        if meta.returncode == 0:
            lines = [line.strip() for line in (meta.stdout or "").splitlines() if line.strip()]
            if lines:
                title = lines[0][:80]
    except Exception:
        logger.warning("No se pudo obtener el título con yt-dlp para %s", clean_url, exc_info=True)

    output_template = str(target_dir / "%(id)s.%(ext)s")
    cmd = [
        ytdlp,
        "--no-playlist",
        "--no-warnings",
        "-f",
        "bestvideo[ext=mp4][height<=1080]+bestaudio[ext=m4a]/best[ext=mp4][height<=1080]/best",
        "--merge-output-format",
        "mp4",
        "-o",
        output_template,
        "--",
        clean_url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as exc:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise AutoClipperError("La descarga del video superó el tiempo máximo permitido.") from exc
    if proc.returncode != 0:
        shutil.rmtree(target_dir, ignore_errors=True)
        detail = (proc.stderr or proc.stdout or "sin detalle").strip()[:300]
        raise AutoClipperError(f"yt-dlp no pudo descargar la URL: {detail}")
    files = sorted(
        (p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"}),
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    if not files:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise AutoClipperError("La descarga finalizó pero no se encontró ningún archivo de video.")
    return files[0], title


def describe_video(info: VideoInfo) -> str:
    return (
        f"{info.filename} · {format_seconds(info.duration_seconds)} · {info.width}×{info.height} · "
        f"{info.fps:.2f} fps · {info.video_codec.upper()} · {format_bytes(info.size_bytes)} · "
        f"orientación {info.orientation}"
    )
