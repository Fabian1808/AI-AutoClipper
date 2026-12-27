"""Importación y validación de videos mediante FFprobe/FFmpeg."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path

from pydantic import BaseModel

from config import SUPPORTED_VIDEO_EXTENSIONS
from core.errors import VideoValidationError

logger = logging.getLogger(__name__)


class VideoInfo(BaseModel):
    path: str
    filename: str
    duration_seconds: float
    width: int
    height: int
    fps: float
    video_codec: str
    audio_codec: str | None = None
    has_audio: bool = False
    size_bytes: int = 0
    bit_rate: int = 0
    orientation: str = "horizontal"
    container: str = ""
    meta_title: str = ""


GENERIC_VIDEO_NAMES = {
    "video", "videoplayback", "download", "output", "input", "clip", "temp", "movie",
    "recording", "screenrecording", "screen", "export", "final", "original", "untitled",
    "sin titulo", "nuevo", "media", "file", "archivo", "vid", "mp4",
}


def derive_video_title(filename: str, meta_title: str = "", max_length: int = 80) -> str:
    """Extrae un título legible desde metadata del contenedor o nombre de archivo.

    Devuelve cadena vacía si el nombre es genérico (ej. `videoplayback.mp4`) para
    que el pipeline pueda generar un título con IA a partir de la transcripción.
    """
    candidates = [meta_title or "", Path(filename or "").stem]
    for raw in candidates:
        cleaned = re.sub(r"[_\-.]+", " ", str(raw))
        cleaned = " ".join(cleaned.replace('"', "").split()).strip()
        if len(cleaned) < 4:
            continue
        low = cleaned.lower()
        low_no_digits = re.sub(r"[\s0-9]+", "", low)
        if low in GENERIC_VIDEO_NAMES or low_no_digits in GENERIC_VIDEO_NAMES:
            continue
        if re.fullmatch(r"[0-9a-f\s]+", low) or re.fullmatch(r"[\d\s]+", low):
            continue
        if re.fullmatch(r"(?:vid|img|mov|dsc|pxl|rec|clip)\s*\d.*", low):
            continue
        if len(cleaned) > max_length:
            cleaned = cleaned[: max_length - 1].rsplit(" ", 1)[0].rstrip(",;:-") + "…"
        return cleaned
    return ""


def _run(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)


def _parse_fps(raw: str | None) -> float:
    if not raw or raw in ("0/0", "N/A"):
        return 0.0
    try:
        value = float(Fraction(raw))
        return value if math.isfinite(value) and 0 < value <= 240 else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def ffprobe_json(path: str | Path, timeout: int = 60) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path),
    ]
    try:
        proc = _run(cmd, timeout=timeout)
    except FileNotFoundError as exc:
        raise VideoValidationError("FFprobe no está instalado o no está en el PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise VideoValidationError("FFprobe tardó demasiado en analizar el archivo.") from exc
    if proc.returncode != 0:
        raise VideoValidationError(f"FFprobe no pudo leer el archivo: {proc.stderr.strip()[:300]}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise VideoValidationError("FFprobe devolvió una respuesta ilegible.") from exc


def validate_video(path: str | Path, max_upload_mb: int | None = None) -> VideoInfo:
    """Valida extensión, contenedor, streams, duración y decodificación real."""
    path = Path(path)
    if not path.is_file():
        raise VideoValidationError("El archivo seleccionado no existe o no es accesible.")
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(e.lstrip(".").upper() for e in SUPPORTED_VIDEO_EXTENSIONS))
        raise VideoValidationError(f"Formato «{suffix or 'sin extensión'}» no soportado. Formatos válidos: {allowed}.")
    size = path.stat().st_size
    if size <= 0:
        raise VideoValidationError("El archivo está vacío.")
    if max_upload_mb and size > max_upload_mb * 1024 * 1024:
        raise VideoValidationError(f"El archivo supera el límite configurado de {max_upload_mb} MB.")

    probe = ffprobe_json(path)
    streams = probe.get("streams", [])
    fmt = probe.get("format", {}) or {}
    video_streams = [s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not video_streams:
        raise VideoValidationError("El archivo no contiene una pista de video válida.")
    if not audio_streams:
        raise VideoValidationError(
            "El video no tiene pista de audio. AI AutoClipper necesita voz para transcribir y seleccionar momentos."
        )
    video = video_streams[0]
    audio = audio_streams[0]
    width = int(video.get("width") or 0)
    height = int(video.get("height") or 0)
    # Videos grabados en vertical con rotación por metadata.
    rotation = 0
    for side_data in video.get("side_data_list", []) or []:
        if "rotation" in side_data:
            try:
                rotation = int(float(side_data["rotation"]))
            except (TypeError, ValueError):
                rotation = 0
    if abs(rotation) % 180 == 90:
        width, height = height, width
    if width <= 0 or height <= 0:
        raise VideoValidationError("No se pudo determinar la resolución del video.")

    duration = 0.0
    for candidate in (fmt.get("duration"), video.get("duration"), audio.get("duration")):
        try:
            value = float(candidate)
            if math.isfinite(value) and value > 0:
                duration = value
                break
        except (TypeError, ValueError):
            continue
    if duration < 1.0:
        raise VideoValidationError(f"La duración del video ({duration:.2f} s) es demasiado corta para generar clips.")
    if duration > 12 * 3600:
        raise VideoValidationError("El video supera las 12 horas; divídelo antes de procesarlo.")

    fps = _parse_fps(video.get("avg_frame_rate")) or _parse_fps(video.get("r_frame_rate")) or 30.0
    aspect = width / height
    orientation = "vertical" if aspect < 0.85 else ("horizontal" if aspect > 1.15 else "cuadrado")

    # Comprobación real de decodificación (un frame de video y medio segundo de audio).
    for map_arg in ("0:v:0", "0:a:0"):
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", map_arg]
        cmd += ["-frames:v", "1"] if map_arg.startswith("0:v") else ["-t", "0.5"]
        cmd += ["-f", "null", "-"]
        try:
            proc = _run(cmd, timeout=90)
        except subprocess.TimeoutExpired as exc:
            raise VideoValidationError("FFmpeg tardó demasiado en decodificar una muestra del archivo.") from exc
        if proc.returncode != 0:
            raise VideoValidationError(f"El archivo no se puede decodificar correctamente: {proc.stderr.strip()[:300]}")

    try:
        bit_rate = int(float(fmt.get("bit_rate") or 0))
    except (TypeError, ValueError):
        bit_rate = 0

    tags = fmt.get("tags") or {}
    meta_title = ""
    if isinstance(tags, dict):
        for key, value in tags.items():
            if str(key).lower() == "title" and value:
                meta_title = str(value).strip()[:120]
                break

    return VideoInfo(
        path=str(path.resolve()),
        filename=path.name,
        duration_seconds=round(duration, 3),
        width=width,
        height=height,
        fps=round(fps, 3),
        video_codec=str(video.get("codec_name") or "desconocido"),
        audio_codec=audio.get("codec_name"),
        has_audio=True,
        size_bytes=size,
        bit_rate=bit_rate,
        orientation=orientation,
        container=str(fmt.get("format_name") or ""),
        meta_title=meta_title,
    )


def sha256_file(path: str | Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def extract_thumbnail(video_path: str | Path, output_path: str | Path, at_seconds: float | None = None) -> Path | None:
    """Extrae un fotograma representativo en JPG. Nunca lanza si solo falla la miniatura."""
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = max(0.2, at_seconds) if at_seconds is not None else 1.0
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-nostdin", "-ss", f"{timestamp:.3f}", "-i", str(video_path),
        "-frames:v", "1", "-vf", "scale=640:-2:force_original_aspect_ratio=decrease", "-q:v", "3", str(output_path),
    ]
    proc = _run(cmd, timeout=60)
    if proc.returncode != 0 or not output_path.exists() or output_path.stat().st_size == 0:
        logger.warning("No se pudo extraer miniatura de %s: %s", video_path, proc.stderr.strip()[:200])
        return None
    return output_path


def suggested_thumbnail_time(video_path: str | Path, duration: float) -> float:
    # Evitar el primer segundo (posible fundido a negro).
    for fraction in (0.12, 0.25, 0.05, 0.5, 0.0):
        candidate = min(max(duration * fraction, 0.2), max(0.2, duration - 0.2))
        output = Path("/tmp") / f"ac_thumb_probe_{hash(str(video_path)) & 0xffff}.jpg"
        try:
            result = extract_thumbnail(video_path, output, candidate)
            if result and result.exists() and result.stat().st_size > 1500:
                result.unlink(missing_ok=True)
                return candidate
        finally:
            output.unlink(missing_ok=True)
    return min(1.0, max(0.2, duration - 0.2))


def human_filename(name: str) -> str:
    return re.sub(r"\s+", " ", (name or "").strip()) or "video"
