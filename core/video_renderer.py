"""Renderizado de clips verticales 1080x1920 con FFmpeg (encuadre, subtítulos, audio y progreso real)."""
from __future__ import annotations

import functools
import json
import logging
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

from config import OUTPUT_HEIGHT, OUTPUT_WIDTH, QUALITY_PROFILES, SUBTITLE_TEMPLATES
from core.errors import JobCancelled, RenderingError
from core.frame_planner import (
    EditPlan,
    FaceTrackPlan,
    build_keep_ranges,
    build_piecewise_x_expression,
    plan_face_tracking,
    target_crop_width,
)
from core.moment_analyzer import collect_words
from core.subtitle_generator import (
    apply_subtitle_overrides,
    ass_color_to_rgb_hex,
    compute_title_y,
    generate_subtitles,
    resolve_overlay_title,
)
from core.utils import clamp, format_seconds

logger = logging.getLogger(__name__)
OUTPUT_FPS = 30
PREVIEW_WIDTH = 540
PREVIEW_HEIGHT = 960


class RenderRequest(BaseModel):
    video_path: str
    output_path: str
    work_dir: str | None = None
    srt_path: str | None = None
    transcript: dict[str, Any]
    video_duration: float
    source_width: int
    source_height: int
    source_fps: float = 30.0
    start: float
    end: float
    title: str = ""
    video_title: str = ""
    show_title: bool = True
    title_source: str = "video"
    title_color: str = "blanco"
    title_position: str = "auto"
    title_fade: bool = True
    progress_bar: bool = True
    watermark_path: str = ""
    bg_music_path: str = ""
    bg_music_volume: float = 0.14
    subtitle_overrides: dict[str, str] = Field(default_factory=dict)
    keywords: list[str] = Field(default_factory=list)
    template: str = "moderno"
    framing_mode: str = "auto"
    zoom: bool = False
    remove_silences: bool = True
    words_per_caption: int = 5
    quality: str = "equilibrada"
    encoder_preference: str = "auto"
    preview: bool = False
    silence_min_duration: float = 1.0
    face_sample_fps: float = 2.0


class RenderResult(BaseModel):
    output_path: str
    srt_path: str
    actual_duration: float
    planned_duration: float
    framing_used: str
    face_detected: bool = False
    face_confidence: float = 0.0
    face_reason: str = ""
    encoder: str
    removed_silence_seconds: float = 0.0
    keep_ranges: list[list[float]] = Field(default_factory=list)
    cue_count: int = 0
    elapsed_seconds: float = 0.0
    notes: list[str] = Field(default_factory=list)


@functools.lru_cache(maxsize=16)
def ffmpeg_has_encoder(name: str) -> bool:
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL
        )
    except Exception:
        return False
    pattern = re.compile(rf"^\s*V\S*\s+{re.escape(name)}\s", re.MULTILINE)
    return bool(pattern.search(proc.stdout or ""))


def choose_video_encoder(preference: str, quality: str, preview: bool = False) -> str:
    has_nvenc = ffmpeg_has_encoder("h264_nvenc")
    pref = (preference or "auto").lower()
    if pref == "libx264":
        return "libx264"
    if pref == "h264_nvenc":
        return "h264_nvenc" if has_nvenc else "libx264"
    # auto: NVENC para preview/rápida/equilibrada; x264 para máxima calidad.
    if preview:
        return "h264_nvenc" if has_nvenc else "libx264"
    if quality == "alta":
        return "libx264"
    return "h264_nvenc" if has_nvenc else "libx264"


def _encoder_args(encoder: str, quality: str, preview: bool) -> list[str]:
    profile = QUALITY_PROFILES.get(quality, QUALITY_PROFILES["equilibrada"])
    if encoder == "h264_nvenc":
        preset = profile.preview_nvenc_preset if preview else profile.nvenc_preset
        cq = profile.preview_nvenc_cq if preview else profile.nvenc_cq
        return [
            "-c:v", "h264_nvenc", "-preset", preset, "-rc", "vbr", "-cq", str(cq), "-b:v", "0",
            "-profile:v", "high", "-pix_fmt", "yuv420p", "-g", "60", "-r", str(OUTPUT_FPS),
        ]
    preset = profile.preview_x264_preset if preview else profile.x264_preset
    crf = profile.preview_crf if preview else profile.x264_crf
    return [
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-profile:v", "high",
        "-pix_fmt", "yuv420p", "-g", "60", "-r", str(OUTPUT_FPS),
    ]


def _escape_filter_path(path: Path) -> str:
    # FFmpeg filtergraph: escapar backslashes, dos puntos y comillas simples.
    text = str(path.resolve()).replace("\\", "/")
    text = text.replace(":", "\\:").replace("'", "\\'")
    return text


def _build_filter_script(
    *,
    req: RenderRequest,
    edit_plan: EditPlan,
    plan: FaceTrackPlan,
    framing_used: str,
    ass_path: Path,
    width: int,
    height: int,
    use_bg_music: bool = False,
) -> tuple[str, float]:
    lines: list[str] = []
    seek_start = max(0.0, req.start - 0.75)
    ranges = edit_plan.keep_ranges
    for index, (range_start, range_end) in enumerate(ranges):
        rel_start = max(0.0, range_start - seek_start)
        rel_end = max(rel_start + 0.02, range_end - seek_start)
        seg_dur = rel_end - rel_start
        lines.append(f"[0:v]trim=start={rel_start:.3f}:end={rel_end:.3f},setpts=PTS-STARTPTS[v{index}]")
        if len(ranges) > 1 and seg_dur > 0.08:
            fade = min(0.03, seg_dur * 0.25)
            fade_out_start = max(0.0, seg_dur - fade)
            lines.append(
                f"[0:a]atrim=start={rel_start:.3f}:end={rel_end:.3f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:st=0:d={fade:.3f},afade=t=out:st={fade_out_start:.3f}:d={fade:.3f}[a{index}]"
            )
        else:
            lines.append(f"[0:a]atrim=start={rel_start:.3f}:end={rel_end:.3f},asetpts=PTS-STARTPTS[a{index}]")
    if len(ranges) == 1:
        vbase, abase = "v0", "a0"
    else:
        inputs = "".join(f"[v{i}][a{i}]" for i in range(len(ranges)))
        lines.append(f"{inputs}concat=n={len(ranges)}:v=1:a=1[vbase][abase]")
        vbase, abase = "vbase", "abase"

    lines.append(f"[{vbase}]fps={OUTPUT_FPS}[vpre]")
    if framing_used == "rostro":
        crop_w = plan.crop_width
        x_expr = build_piecewise_x_expression(plan.points)
        lines.append(
            f"[vpre]crop=w={crop_w}:h=ih:x='{x_expr}':y=0,scale={width}:{height}:flags=lanczos,setsar=1[vframe]"
        )
    elif framing_used == "centro":
        crop_w = target_crop_width(req.source_width, req.source_height)
        lines.append(
            f"[vpre]crop=w={crop_w}:h=ih:x=(iw-{crop_w})/2:y=0,scale={width}:{height}:flags=lanczos,setsar=1[vframe]"
        )
    elif framing_used == "vertical":
        lines.append(
            f"[vpre]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height},setsar=1[vframe]"
        )
    else:  # blur (fondo desenfocado)
        blur_radius = 32 if width >= 900 else 16
        lines.append("[vpre]split=2[vbg0][vfg0]")
        lines.append(
            f"[vbg0]scale={width}:{height}:force_original_aspect_ratio=increase:flags=bilinear,"
            f"crop={width}:{height},boxblur={blur_radius}:2,eq=brightness=-0.12:saturation=0.85[vbg]"
        )
        lines.append(
            f"[vfg0]scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2:"
            "flags=lanczos,setsar=1[vfg]"
        )
        lines.append("[vbg][vfg]overlay=(W-w)/2:(H-h)/2:shortest=1,setsar=1[vframe]")

    subtitle_input = "vframe"
    if req.zoom:
        total_frames = max(1, int(round(edit_plan.output_duration * OUTPUT_FPS)))
        zoom_expr = f"min(1.0+0.06*on/{total_frames},1.06)"
        lines.append(
            f"[vframe]zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d=1:s={width}x{height}:fps={OUTPUT_FPS}[vzoom]"
        )
        subtitle_input = "vzoom"
    lines.append(f"[{subtitle_input}]ass=filename='{_escape_filter_path(ass_path)}'[vsub]")
    final_video = "vsub"

    watermark = Path(req.watermark_path).expanduser() if (req.watermark_path or "").strip() else None
    if watermark is not None and watermark.is_file():
        wm_w = max(48, int(round(width * 0.14)))
        margin = max(18, int(round(width * 0.035)))
        lines.append(
            f"movie=filename='{_escape_filter_path(watermark)}',"
            f"scale={wm_w}:-1:flags=lanczos,format=rgba,colorchannelmixer=aa=0.72[vwm]"
        )
        lines.append(f"[{final_video}][vwm]overlay=W-w-{margin}:{margin}[vwithwm]")
        final_video = "vwithwm"

    if req.progress_bar:
        tpl = SUBTITLE_TEMPLATES.get(req.template, SUBTITLE_TEMPLATES["moderno"])
        bar_color = ass_color_to_rgb_hex(tpl.accent)
        bar_h = 10 if width >= 900 else 6
        dur_safe = max(0.5, float(edit_plan.output_duration))
        lines.append(f"[{final_video}]drawbox=x=0:y=ih-{bar_h}:w=iw:h={bar_h}:color=black@0.45:t=fill[vtrack]")
        lines.append(
            f"color=c={bar_color}@0.95:s={width}x{bar_h}:d={dur_safe:.3f}:r={OUTPUT_FPS}[vbar]"
        )
        lines.append(
            f"[vtrack][vbar]overlay=x='-W*(1-min(t/{dur_safe:.3f}\\,1))':y=H-{bar_h}:shortest=1[vout]"
        )
    else:
        lines.append(f"[{final_video}]null[vout]")

    if use_bg_music:
        dur_safe = max(0.5, float(edit_plan.output_duration))
        vol = clamp(float(req.bg_music_volume), 0.0, 0.6)
        fade_out_st = max(0.0, dur_safe - 0.8)
        lines.append(f"[{abase}]asplit=2[avsc][avmix]")
        lines.append(
            f"[1:a]atrim=0:{dur_safe:.3f},asetpts=PTS-STARTPTS,volume={vol:.3f},"
            f"afade=t=in:st=0:d=0.6,afade=t=out:st={fade_out_st:.3f}:d=0.8[amraw]"
        )
        lines.append("[amraw][avsc]sidechaincompress=threshold=0.03:ratio=6:attack=25:release=250[amduck]")
        lines.append("[avmix][amduck]amix=inputs=2:duration=first:dropout_transition=0,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[aout]")
    else:
        lines.append(f"[{abase}]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[aout]")
    return ";\n".join(lines) + "\n", seek_start


def _probe_output(path: Path, width: int, height: int, expected_duration: float) -> float:
    if not path.is_file() or path.stat().st_size < 5000:
        raise RenderingError("FFmpeg terminó sin generar un MP4 válido.")
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
        )
    except Exception as exc:
        raise RenderingError(f"No se pudo verificar el MP4 generado: {exc}") from exc
    if proc.returncode != 0:
        raise RenderingError(f"El MP4 generado no se puede leer con FFprobe: {proc.stderr.strip()[:200]}")
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not video or not audio:
        raise RenderingError("El MP4 generado no contiene video y audio.")
    if video.get("codec_name") != "h264":
        raise RenderingError(f"Códec de video inesperado: {video.get('codec_name')} (se esperaba h264).")
    if audio.get("codec_name") != "aac":
        raise RenderingError(f"Códec de audio inesperado: {audio.get('codec_name')} (se esperaba aac).")
    if int(video.get("width") or 0) != width or int(video.get("height") or 0) != height:
        raise RenderingError(
            f"Resolución inesperada {video.get('width')}x{video.get('height')} (se esperaba {width}x{height})."
        )
    try:
        duration = float((data.get("format") or {}).get("duration") or video.get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration) or duration <= 0:
        raise RenderingError("No se pudo determinar la duración del MP4 generado.")
    tolerance = max(0.85, expected_duration * 0.09)
    if abs(duration - expected_duration) > tolerance:
        raise RenderingError(
            f"La duración renderizada ({duration:.2f}s) no coincide con la esperada ({expected_duration:.2f}s)."
        )
    return round(duration, 3)


def _run_ffmpeg(
    cmd: list[str],
    *,
    expected_duration: float,
    progress_cb: Callable[[float], None] | None,
    cancel_check: Callable[[], bool] | None,
) -> None:
    errors: list[str] = []
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            text=True, bufsize=1, errors="replace",
        )
    except FileNotFoundError as exc:
        raise RenderingError("FFmpeg no está instalado o no está en el PATH.") from exc
    try:
        if proc.stdout is not None:
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if cancel_check and cancel_check():
                    proc.terminate()
                    try:
                        proc.wait(timeout=4)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise JobCancelled("Renderizado cancelado por el usuario")
                if line.startswith("out_time_us="):
                    try:
                        microseconds = int(line.split("=", 1)[1])
                        if microseconds >= 0 and progress_cb:
                            progress_cb(clamp(microseconds / 1_000_000 / max(expected_duration, 0.1), 0.0, 1.0))
                    except ValueError:
                        pass
                elif line and not line.startswith(("progress=", "frame=", "fps=", "stream_", "bitrate=", "total_size=", "out_time_", "dup_frames=", "drop_frames=", "speed=")):
                    if len(errors) < 40:
                        errors.append(line)
        returncode = proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
    if returncode != 0:
        tail = " | ".join(errors[-8:]) if errors else "sin detalle"
        raise RenderingError(f"FFmpeg falló (código {returncode}): {tail[:700]}")


def render_clip(
    req: RenderRequest,
    *,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> RenderResult:
    """Renderiza un clip completo y verifica el MP4 resultante."""
    started = time.perf_counter()
    start, end = sorted((float(req.start), float(req.end)))
    start = clamp(start, 0.0, req.video_duration)
    end = clamp(end, 0.0, req.video_duration)
    if end - start < 1.0:
        raise RenderingError("El rango del clip es demasiado corto para renderizar.")

    def report(fraction: float, message: str) -> None:
        if progress_cb:
            progress_cb(clamp(fraction, 0.0, 1.0), message)

    def check_cancel() -> None:
        if cancel_check and cancel_check():
            raise JobCancelled("Renderizado cancelado por el usuario")

    check_cancel()
    output_path = Path(req.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(req.work_dir) if req.work_dir else output_path.parent
    work_dir.mkdir(parents=True, exist_ok=True)
    srt_path = Path(req.srt_path) if req.srt_path else output_path.with_suffix(".srt")
    ass_path = work_dir / f"{output_path.stem}.ass"
    filter_path = work_dir / f"{output_path.stem}.filter.txt"

    width, height = (PREVIEW_WIDTH, PREVIEW_HEIGHT) if req.preview else (OUTPUT_WIDTH, OUTPUT_HEIGHT)
    notes: list[str] = []
    report(0.01, "Planificando edición…")

    words = collect_words(req.transcript, req.video_duration)
    edit_plan = build_keep_ranges(
        start, end, words, enabled=req.remove_silences, silence_min_duration=req.silence_min_duration
    )
    if edit_plan.output_duration < 1.0:
        raise RenderingError("El clip quedaría demasiado corto tras eliminar silencios.")

    # ---------------------------------------------------------------- encuadre
    source_aspect = req.source_width / max(1, req.source_height)
    requested_mode = (req.framing_mode or "auto").lower()
    framing_used = "blur"
    face_plan = FaceTrackPlan(False, target_crop_width(req.source_width, req.source_height), reason="no aplica")
    if source_aspect <= 0.85:
        framing_used = "vertical"
    elif requested_mode == "blur":
        framing_used = "blur"
    elif requested_mode == "centro":
        framing_used = "centro"
    elif requested_mode in {"auto", "rostro"}:
        report(0.02, "Detectando rostros para el encuadre…")
        try:
            face_plan = plan_face_tracking(
                req.video_path,
                keep_ranges=edit_plan.keep_ranges,
                output_duration=edit_plan.output_duration,
                source_width=req.source_width,
                source_height=req.source_height,
                source_fps=req.source_fps,
                sample_fps=req.face_sample_fps,
                cancel_check=cancel_check,
            )
        except JobCancelled:
            raise
        except Exception as exc:
            if cancel_check and cancel_check():
                raise JobCancelled("Renderizado cancelado por el usuario")
            logger.warning("Planificación facial falló; se usará fondo desenfocado: %s", exc)
            face_plan = FaceTrackPlan(False, target_crop_width(req.source_width, req.source_height), reason=f"error: {exc}")
        if face_plan.tracking:
            framing_used = "rostro"
            notes.append(f"Encuadre con seguimiento facial: {face_plan.reason}.")
        else:
            framing_used = "blur"
            notes.append(
                f"Sin seguimiento facial fiable ({face_plan.reason}); se usó fondo desenfocado para no perder contenido."
            )
    else:
        framing_used = "blur"
    check_cancel()

    # ----------------------------------------------------- subtítulos y título
    overlay_title, overlay_subtitle = ("", "")
    if req.show_title:
        overlay_title, overlay_subtitle = resolve_overlay_title(req.video_title, req.title, req.title_source)
    effective_transcript = apply_subtitle_overrides(req.transcript, req.subtitle_overrides)
    title_y = compute_title_y(framing_used, req.source_width, req.source_height, req.title_position)
    try:
        subtitle_info = generate_subtitles(
            effective_transcript,
            keep_ranges=edit_plan.keep_ranges,
            video_duration=req.video_duration,
            keywords=req.keywords,
            template_key=req.template,
            max_words=req.words_per_caption,
            ass_path=ass_path,
            srt_path=srt_path,
            title_text=overlay_title,
            title_subtitle=overlay_subtitle,
            title_y=title_y,
            title_color=req.title_color,
            title_fade=req.title_fade,
        )
    except ValueError as exc:
        raise RenderingError(str(exc)) from exc

    # ---------------------------------------------------------------- FFmpeg
    bg_music_file = Path(req.bg_music_path).expanduser() if (req.bg_music_path or "").strip() else None
    use_bg_music = bool(bg_music_file is not None and bg_music_file.is_file() and req.bg_music_volume > 0)
    filter_script, seek_start = _build_filter_script(
        req=req, edit_plan=edit_plan, plan=face_plan, framing_used=framing_used,
        ass_path=ass_path, width=width, height=height, use_bg_music=use_bg_music,
    )
    filter_path.write_text(filter_script, encoding="utf-8")
    planned = edit_plan.output_duration
    profile = QUALITY_PROFILES.get(req.quality, QUALITY_PROFILES["equilibrada"])
    audio_bitrate = "128k" if req.preview else profile.audio_bitrate
    encoder = choose_video_encoder(req.encoder_preference, req.quality, preview=req.preview)
    attempts = [encoder]
    if encoder == "h264_nvenc" and "libx264" not in attempts:
        attempts.append("libx264")

    last_error: Exception | None = None
    actual_duration = 0.0
    used_encoder = encoder
    extra_inputs = ["-stream_loop", "-1", "-i", str(bg_music_file)] if use_bg_music and bg_music_file else []
    for attempt_index, attempt_encoder in enumerate(attempts):
        check_cancel()
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-nostdin", "-loglevel", "error",
            "-ss", f"{seek_start:.3f}", "-i", req.video_path,
            *extra_inputs,
            "-filter_complex_script", str(filter_path),
            "-map", "[vout]", "-map", "[aout]",
            *_encoder_args(attempt_encoder, req.quality, req.preview),
            "-c:a", "aac", "-b:a", audio_bitrate, "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", "-progress", "pipe:1", "-nostats", str(output_path),
        ]
        logger.info(
            "Render %s: encoder=%s framing=%s dur=%.2fs (original %.2fs, silencios quitados %.2fs)",
            output_path.name, attempt_encoder, framing_used, planned, end - start, edit_plan.removed_seconds,
        )
        try:
            _run_ffmpeg(
                cmd, expected_duration=planned,
                progress_cb=lambda fraction, m="": report(0.04 + 0.94 * fraction, "Renderizando clip…"),
                cancel_check=cancel_check,
            )
            actual_duration = _probe_output(output_path, width, height, planned)
            used_encoder = attempt_encoder
            last_error = None
            break
        except JobCancelled:
            output_path.unlink(missing_ok=True)
            raise
        except RenderingError as exc:
            last_error = exc
            logger.warning("Render con %s falló: %s", attempt_encoder, exc)
            output_path.unlink(missing_ok=True)
            if attempt_encoder == "h264_nvenc" and attempt_index + 1 < len(attempts):
                notes.append("NVENC falló; se reintentó con libx264 (CPU).")
                continue
            break
    if last_error is not None:
        raise RenderingError(str(last_error))

    elapsed = round(time.perf_counter() - started, 2)
    if used_encoder != encoder:
        notes.append(f"Codificador utilizado: {used_encoder}.")
    report(1.0, f"Clip renderizado en {elapsed:.1f}s.")
    return RenderResult(
        output_path=str(output_path.resolve()),
        srt_path=str(srt_path.resolve()),
        actual_duration=actual_duration,
        planned_duration=planned,
        framing_used=framing_used,
        face_detected=face_plan.tracking,
        face_confidence=face_plan.confidence,
        face_reason=face_plan.reason,
        encoder=used_encoder,
        removed_silence_seconds=edit_plan.removed_seconds,
        keep_ranges=[[a, b] for a, b in edit_plan.keep_ranges],
        cue_count=subtitle_info.cue_count,
        elapsed_seconds=elapsed,
        notes=notes,
    )
