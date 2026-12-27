"""Renderizadores HTML del dashboard (sin lógica de negocio, solo presentación)."""
from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

from config import PRESETS, QUALITY_PROFILES, SUBTITLE_TEMPLATES, TITLE_COLORS, WHISPER_MODELS, get_preset
from core.utils import format_bytes, format_seconds
from database.models import Clip, Job

STATUS_META: dict[str, tuple[str, str, str]] = {
    "queued": ("En cola", "gray", "◷"),
    "analyzing": ("Analizando", "purple", "◉"),
    "awaiting_review": ("Listo para revisar", "teal", "✦"),
    "export_queued": ("Exportación en cola", "amber", "◷"),
    "exporting": ("Exportando", "amber", "◉"),
    "completed": ("Completado", "green", "✓"),
    "failed": ("Error", "red", "✕"),
    "cancelled": ("Cancelado", "gray", "⊘"),
}
CLIP_STATUS_META: dict[str, tuple[str, str]] = {
    "candidate": ("Candidato", "blue"),
    "preview": ("Vista previa", "purple"),
    "exported": ("Exportado", "green"),
    "failed": ("Error", "red"),
}
FRAMING_LABELS = {
    "auto": "Automático (rostros → fondo desenfocado)",
    "rostro": "Seguimiento de rostro",
    "centro": "Centro",
    "blur": "Fondo desenfocado",
}
SCORE_LABELS: list[tuple[str, str]] = [
    ("interes", "Interés"),
    ("claridad", "Claridad"),
    ("coherencia", "Coherencia"),
    ("contexto", "Contexto"),
    ("retencion", "Retención"),
    ("inicio", "Inicio"),
    ("cierre", "Cierre"),
]
WHISPER_LABELS = {
    "tiny": "tiny · ~75 MB · muy rápido",
    "base": "base · ~145 MB · rápido",
    "small": "small · ~480 MB · recomendado",
    "medium": "medium · ~1,5 GB · precisa",
    "large-v3": "large-v3 · ~3,1 GB · máxima precisión",
    "large-v3-turbo": "large-v3-turbo · ~1,6 GB · precisa y rápida",
}
PROCESSING_STATUSES = {"queued", "analyzing", "export_queued", "exporting"}


def e(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def file_url(path: str | Path | None) -> str:
    if not path:
        return ""
    return "/gradio_api/file=" + quote(str(Path(path).resolve()), safe="")


def _fmt_date(raw: str | None) -> str:
    if not raw:
        return "—"
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            return dt.strftime("%d/%m/%Y %H:%M")
        return dt.astimezone().strftime("%d/%m/%Y %H:%M")
    except ValueError:
        return raw[:16].replace("T", " ")


def _tc(seconds: float | None) -> str:
    return format_seconds(float(seconds or 0.0))


def _clock(seconds: float | None) -> str:
    total = max(0, int(round(float(seconds or 0.0))))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def badge(text: str, color: str = "gray", dot: bool = False) -> str:
    marker = '<span class="ac-dot"></span>' if dot else ""
    return f'<span class="ac-badge {e(color)}">{marker}{e(text)}</span>'


def status_badge(status: str) -> str:
    label, color, icon = STATUS_META.get(status, (status, "gray", "•"))
    return f'<span class="ac-badge {color}">{e(icon)} {e(label)}</span>'


def clip_status_badge(status: str) -> str:
    label, color = CLIP_STATUS_META.get(status, (status, "gray"))
    return badge(label, color)


def banner(text: str, kind: str = "info", icon: str | None = None, title: str = "") -> str:
    icons = {"info": "💡", "ok": "✅", "warn": "⚠️", "err": "⛔"}
    icon_html = f'<span class="ac-banner-icon">{e(icon or icons.get(kind, "💡"))}</span>'
    title_html = f"<strong>{e(title)}</strong> " if title else ""
    return f'<div class="ac-banner {e(kind)}">{icon_html}<div>{title_html}{e(text)}</div></div>'


def message_html(text: str, kind: str = "info", icon: str | None = None, title: str = "") -> str:
    if not text:
        return ""
    return banner(text, kind, icon, title)


def empty_state(icon: str, title: str, text: str) -> str:
    return (
        f'<div class="ac-empty"><div class="ac-empty-icon">{e(icon)}</div>'
        f"<strong>{e(title)}</strong><p>{e(text)}</p></div>"
    )


def progress_card(phase: str, message: str, percent: float, active: bool = True) -> str:
    width = max(0.0, min(100.0, float(percent or 0.0)))
    fill_class = " active" if active and width < 100 else ""
    return (
        '<div class="ac-progress-wrap">'
        '<div class="ac-progress-head">'
        f'<span class="ac-progress-phase">{e(phase or "Procesando…")}</span>'
        f'<span class="ac-progress-pct">{width:.0f}%</span></div>'
        f'<div class="ac-progress-bar"><div class="ac-progress-fill{fill_class}" style="width:{width:.1f}%"></div></div>'
        f'<div class="ac-progress-msg">{e(message or "")}</div></div>'
    )


# --------------------------------------------------------------------- topbar
def render_brand() -> str:
    return (
        '<div class="ac-brand-inner">'
        '<div class="ac-logo"><svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<path d="M8 5.5v13l10.5-6.5L8 5.5z" fill="white"/>'
        '<path d="M4.5 7.5v9" stroke="white" stroke-width="2" stroke-linecap="round" opacity=".75"/>'
        "</svg></div>"
        "<div><h1>AI <span>AutoClipper</span></h1>"
        "<p>Clips verticales 1080×1920 con IA 100 % local · Whisper + Ollama + FFmpeg</p></div></div>"
    )


def render_hardware_chip(hw, settings) -> str:
    gpu_label = "Sin GPU NVIDIA"
    if hw.gpu_name:
        gpu_label = f"{hw.gpu_name} · {hw.vram_total_mb / 1024:.0f} GB VRAM"
    chips: list[str] = []
    chips.append(
        f'<span class="ac-chip {"ok" if hw.cuda_available else "warn"}"><span class="ac-dot"></span>'
        f"{e(gpu_label)} · CUDA {'disponible' if hw.cuda_available else 'no disponible'}</span>"
    )
    device_label = {"auto": "Automático", "cuda": "GPU (CUDA)", "cpu": "CPU"}.get(settings.device, settings.device)
    chips.append(
        f'<span class="ac-chip"><span class="ac-dot"></span>Whisper: {e(device_label)} · modelo {e(settings.whisper_model)}</span>'
    )
    chips.append(f'<span class="ac-chip"><span class="ac-dot"></span>CPU {e(hw.cpu_cores_logical or "?")} hilos · RAM libre {hw.ram_available_gb:.1f} GB</span>')
    ffmpeg_label = f"FFmpeg {hw.ffmpeg_version or '?'}"
    if hw.ffmpeg_nvenc:
        ffmpeg_label += " · NVENC"
    chips.append(f'<span class="ac-chip {"ok" if hw.ffmpeg_version else "bad"}"><span class="ac-dot"></span>{e(ffmpeg_label)}</span>')
    if hw.ollama_connected:
        n = len(hw.ollama_models)
        chips.append(
            f'<span class="ac-chip ok"><span class="ac-dot"></span>Ollama conectado · {n} modelo{"s" if n != 1 else ""}</span>'
        )
    else:
        chips.append('<span class="ac-chip bad"><span class="ac-dot"></span>Ollama sin conexión</span>')
    chips.append(f'<span class="ac-chip"><span class="ac-dot"></span>Disco libre {hw.disk_free_gb:.0f} GB</span>')
    return f'<div class="ac-chip-bar">{"".join(chips)}</div>'


def render_hardware_diagnostics(hw, settings) -> str:
    rows: list[tuple[str, str]] = [
        ("Sistema", hw.os_name or "—"),
        ("CPU", f"{hw.cpu_name or '—'} ({hw.cpu_cores_physical} núcleos / {hw.cpu_cores_logical} hilos)"),
        ("Memoria RAM", f"{hw.ram_total_gb:.1f} GB totales · {hw.ram_available_gb:.1f} GB disponibles"),
        ("Disco libre", f"{hw.disk_free_gb:.0f} GB"),
        ("GPU", f"{hw.gpu_name or 'No se detectó GPU NVIDIA'} · driver {hw.driver_version or '—'}"),
        ("VRAM", f"{hw.vram_total_mb} MB totales · {hw.vram_free_mb} MB libres" if hw.gpu_name else "—"),
        ("CUDA / CTranslate2", f"{'Disponible' if hw.cuda_available else 'No disponible'} · CTranslate2 {hw.ctranslate2_version or '?'} · {hw.cuda_device_count} dispositivo(s)"),
        ("FFmpeg", f"{hw.ffmpeg_version or 'No detectado'} · codificador NVENC {'sí' if hw.ffmpeg_nvenc else 'no'}"),
        ("Ollama", f"{hw.ollama_endpoint} · {'Conectado' if hw.ollama_connected else 'Sin conexión'}"),
        ("Modelos Ollama", ", ".join(hw.ollama_models) if hw.ollama_models else "ninguno instalado"),
    ]
    dl = "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in rows)
    errs = ""
    if hw.errors:
        errs = '<ul class="ac-notes">' + "".join(f"<li>{e(err)}</li>" for err in hw.errors) + "</ul>"
    note = (
        '<p class="ac-hint">La transcripción usa Faster-Whisper; si CUDA falla en modo automático se reintenta en CPU. '
        "El análisis usa el modelo de Ollama configurado. El render usa NVENC cuando está disponible o libx264 como alternativa.</p>"
    )
    return (
        '<div class="ac-section-title"><div><div class="ac-kicker">Diagnóstico</div>'
        "<h3>Hardware y servicios locales</h3></div></div>"
        f'<dl class="ac-kv">{dl}</dl>{errs}{note}'
    )


# ------------------------------------------------------------------ dashboard
def _recent_row(job: Job) -> str:
    thumb = ""
    if job.thumbnail_path and Path(job.thumbnail_path).is_file():
        thumb = f'<img src="{e(file_url(job.thumbnail_path))}" alt="Miniatura" loading="lazy">'
    else:
        thumb = "🎬"
    label, color, _icon = STATUS_META.get(job.status, (job.status, "gray", "•"))
    preset_label = get_preset(job.preset).label
    progress = ""
    if job.status in {"queued", "analyzing", "export_queued", "exporting"}:
        progress = f'<span>· {job.progress:.0f}%</span>'
    elif job.status == "failed" and job.error:
        progress = f'<span title="{e(job.error)}">· {e(job.error[:70])}</span>'
    return (
        '<div class="ac-recent-row">'
        f'<div class="ac-thumb">{thumb}</div>'
        f'<div><div class="ac-recent-title">{e(job.filename)}</div>'
        f'<div class="ac-recent-meta">{badge(preset_label, "purple")} {badge(label, color)}'
        f"<span>{_fmt_date(job.created_at)}</span><span>· {_tc(job.duration_seconds)}</span>{progress}</div></div>"
        f'<div class="ac-recent-side"><span class="ac-date">{e(job.phase or "")}</span></div>'
        "</div>"
    )


def render_dashboard(stats: dict[str, int], jobs: list[Job], hw, settings) -> str:
    cards = [
        ("🎬", "", stats.get("total_jobs", 0), "Proyectos", f"{stats.get('processed', 0)} completados · {stats.get('candidates', 0)} clips candidatos"),
        ("⚡", "amber", stats.get("pending", 0), "En proceso o por revisar", "análisis o exportaciones pendientes"),
        ("📱", "green", stats.get("exported_clips", 0), "Clips exportados", "MP4 + SRT listos para publicar"),
        ("🛠", "pink", stats.get("failed", 0), "Proyectos con error", "revisa el detalle en la pestaña Análisis"),
    ]
    stats_html = '<div class="ac-stats">' + "".join(
        f'<div class="ac-stat {e(color)}"><div class="ac-stat-icon">{e(icon)}</div>'
        f'<div class="ac-stat-label">{e(label)}</div><div class="ac-stat-value">{value}</div>'
        f'<div class="ac-stat-sub">{e(sub)}</div></div>'
        for icon, color, value, label, sub in cards
    ) + "</div>"

    if jobs:
        recent = '<div class="ac-recent">' + "".join(_recent_row(job) for job in jobs[:8]) + "</div>"
        recent += '<p class="ac-hint">Selecciona un proyecto en el desplegable superior y pulsa «Abrir» para ver su análisis, editor y exportaciones.</p>'
    else:
        recent = empty_state(
            "🚀", "Todavía no hay proyectos",
            "Ve a «Nuevo proyecto», sube un video y pulsa «Analizar y generar clips». La IA local transcribirá el audio y propondrá los mejores momentos.",
        )
    recent_card = (
        '<div class="ac-card"><div class="ac-section-title"><div><div class="ac-kicker">Actividad</div>'
        "<h3>Proyectos recientes</h3></div></div>" + recent + "</div>"
    )

    steps = [
        ("1", "Sube tu video", "MP4, MOV, MKV, AVI y otros formatos compatibles con FFmpeg."),
        ("2", "Configura el análisis", "Preset, duración (15–90 s, recomendado 30–60 s), cantidad de clips, idioma y calidad."),
        ("3", "IA local", "Faster-Whisper transcribe con timestamps por palabra y Ollama elige los momentos."),
        ("4", "Revisa, edita y exporta", "Ajusta título, tiempos, subtítulos y encuadre; exporta 1080×1920 con SRT y metadatos."),
    ]
    flow_html = '<div class="ac-recent">' + "".join(
        f'<div class="ac-cand" style="padding:12px 14px"><div class="ac-cand-head">'
        f'<div class="ac-cand-index">{e(n)}</div><div style="flex:1"><div class="ac-cand-title">{e(t)}</div>'
        f'<p class="ac-hint" style="margin-top:4px">{e(d)}</p></div></div></div>'
        for n, t, d in steps
    ) + "</div>"
    flow_card = (
        '<div class="ac-card"><div class="ac-section-title"><div><div class="ac-kicker">Flujo de trabajo</div>'
        "<h3>Cómo funciona</h3></div></div>" + flow_html + "</div>"
    )
    system_card = (
        '<div class="ac-card"><div class="ac-section-title"><div><div class="ac-kicker">Sistema</div>'
        "<h3>Estado local</h3></div></div>"
        f'<dl class="ac-kv"><dt>GPU</dt><dd>{e(hw.gpu_name or "Sin GPU NVIDIA")} · CUDA {"disponible" if hw.cuda_available else "no disponible"}</dd>'
        f'<dt>Whisper</dt><dd>dispositivo {e({"auto": "automático", "cuda": "GPU CUDA", "cpu": "CPU"}.get(settings.device, settings.device))} · modelo {e(settings.whisper_model)}</dd>'
        f'<dt>Ollama</dt><dd>{e(settings.ollama_url)} · {"conectado" if hw.ollama_connected else "sin conexión"} · modelo por defecto {e(settings.ollama_model)}</dd>'
        f'<dt>Salida</dt><dd>Vertical 1080×1920 (9:16) · H.264 + AAC · calidad {e(QUALITY_PROFILES.get(settings.export_quality, QUALITY_PROFILES["equilibrada"]).label)}</dd>'
        f"<dt>Carpeta de exportación</dt><dd class=\"ac-path\">{e(settings.export_dir)}</dd></dl></div>"
    )
    return (
        stats_html
        + f'<div class="ac-card">{recent_card}</div>'
        + f'<div class="ac-card" style="margin-top:14px">{flow_card}</div>'
        + f'<div class="ac-card" style="margin-top:14px">{system_card}</div>'
    )


# ---------------------------------------------------------------- new project
def render_preset_preview(preset_key: str) -> str:
    preset = get_preset(preset_key)
    template = SUBTITLE_TEMPLATES.get(preset.template)
    chips = [
        badge(f"Plantilla: {template.label if template else preset.template}", "purple"),
        badge(f"Duración ideal: {preset.ideal_min}–{preset.ideal_max} s", "teal"),
        badge(f"Encuadre: {FRAMING_LABELS.get(preset.framing, preset.framing)}", "blue"),
        badge(f"Zoom: {'sí' if preset.zoom else 'no'}", "amber" if preset.zoom else "gray"),
        badge(f"Silencios: {'se recortan' if preset.remove_silences else 'se conservan'}", "gray"),
        badge(f"Subtítulos: {preset.words_per_caption} palabras", "gray"),
    ]
    weights = preset.weights.normalized()
    weight_txt = " · ".join(f"{label} {int(round(getattr(weights, key) * 100))}%" for key, label in SCORE_LABELS)
    return (
        f'<p class="ac-hint" style="font-size:13px;color:#dbe5f5">{e(preset.description)}</p>'
        f'<div class="ac-tags" style="margin:8px 0 9px">{"".join(chips)}</div>'
        f'<p class="ac-hint"><strong style="color:#cbd6e8">Pesos de selección:</strong> {e(weight_txt)}. '
        f"<strong style=\"color:#cbd6e8\">Criterio de la IA:</strong> {e(preset.prompt_focus)} "
        f"{e(preset.extra_instructions)}</p>"
    )


def render_video_info(info, video_duration: float | None = None) -> str:
    orientation = {"horizontal": "Horizontal (16:9)", "vertical": "Vertical (9:16)", "cuadrado": "Cuadrado (1:1)"}.get(
        getattr(info, "orientation", ""), getattr(info, "orientation", "—")
    )
    audio = (info.audio_codec or "sin audio").upper() if info.has_audio else "SIN AUDIO"
    rows = [
        ("Archivo", info.filename),
        ("Duración", f"{_tc(info.duration_seconds)} ({info.duration_seconds:.1f} s)"),
        ("Resolución", f"{info.width}×{info.height} · {orientation}"),
        ("FPS", f"{info.fps:.2f}"),
        ("Códec de video", info.video_codec.upper()),
        ("Audio", audio),
        ("Tamaño", f"{info.size_bytes / (1024 * 1024):.1f} MB"),
    ]
    if getattr(info, "meta_title", ""):
        rows.insert(1, ("Título detectado", info.meta_title))
    dl = "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in rows)
    out = (
        '<div class="ac-section-title"><div><div class="ac-kicker">Archivo válido</div>'
        "<h3>Información del video</h3></div></div>"
        f'<dl class="ac-kv">{dl}</dl>'
        '<p class="ac-hint">El audio se extrae a un WAV temporal de 16 kHz para transcribirlo; el archivo original no se modifica. '
        "La salida siempre será vertical 1080×1920 (9:16).</p>"
    )
    if not info.has_audio:
        out += banner(
            "Este video no tiene pista de audio: no se podrá transcribir ni generar subtítulos. Añade audio antes de analizarlo.",
            "err", title="Sin audio.",
        )
    if info.duration_seconds < 15:
        out += banner("El video dura menos de 15 segundos; probablemente no se pueda formar ningún clip con la duración mínima.", "warn")
    return out


def render_create_info(settings) -> str:
    whisper = WHISPER_LABELS.get(settings.whisper_model, settings.whisper_model)
    return (
        '<div class="ac-banner info"><span class="ac-banner-icon">💡</span><div>'
        "<strong>Qué ocurrirá al pulsar «Analizar y generar clips»:</strong> "
        "se validará el video, se copiará a la carpeta interna de proyectos y entrará en la cola. "
        "El análisis detecta escenas, extrae el audio, lo transcribe con Faster-Whisper y pide a Ollama que elija los momentos. "
        f"Tu configuración actual: Whisper <code>{e(whisper)}</code>, dispositivo {e(settings.device)}. "
        "El primer uso de un modelo de Whisper puede descargarlo (solo la primera vez) en <code>storage/models/whisper</code>. "
        "Todo el procesamiento ocurre en tu equipo.</div></div>"
    )


# ------------------------------------------------------------------- analysis
def _timings_chips(job: Job) -> str:
    t = job.timings or {}
    parts: list[str] = []
    if t.get("scene_detection"):
        parts.append(f"Escenas {t['scene_detection']:.1f}s")
    if t.get("transcription"):
        parts.append(f"Transcripción {t['transcription']:.1f}s")
    if t.get("ai_analysis"):
        parts.append(f"IA {t['ai_analysis']:.1f}s")
    if t.get("total"):
        parts.append(f"Total {t['total']:.1f}s")
    if t.get("export"):
        parts.append(f"Exportación {t['export']:.1f}s")
    if not parts:
        return ""
    return "".join(badge(p, "gray") for p in parts)


def _pipeline_steps(job: Job) -> str:
    status = job.status
    progress = job.progress
    if status == "awaiting_review":
        active_step = 99
    elif status == "failed":
        active_step = -1
    elif status == "cancelled":
        active_step = -1
    else:
        thresholds = [(5, 0), (12, 1), (56, 2), (93, 3), (100, 4)]
        active_step = 0
        for limit, index in thresholds:
            if progress >= limit:
                active_step = index
    steps = ["Preparar", "Escenas", "Audio y transcripción", "Selección con IA", "Guardar candidatos"]
    parts: list[str] = []
    for index, name in enumerate(steps):
        if status in {"awaiting_review", "completed", "export_queued", "exporting"} or active_step > index:
            css = "done"
            mark = "✓"
        elif active_step == index and status in {"queued", "analyzing"}:
            css = "active"
            mark = "●"
        else:
            css = ""
            mark = str(index + 1)
        parts.append(f'<span class="ac-step {css}">{e(mark)} {e(name)}</span>')
    return '<div class="ac-pipe">' + "".join(parts) + "</div>"


def _engine_badge(job: Job) -> str:
    engine = job.analysis_engine or ""
    if engine.startswith("ollama"):
        return badge(f"IA local · Ollama ({job.ollama_model})", "green")
    if engine == "heuristic_fallback":
        return badge("⚠ Selección heurística de emergencia (sin IA)", "amber")
    return badge("Motor desconocido", "gray")


def _score_cells(scores: dict[str, Any]) -> str:
    cells: list[str] = []
    for key, label in SCORE_LABELS:
        raw = scores.get(key)
        try:
            value = f"{float(raw):.1f}" if raw is not None else "—"
        except (TypeError, ValueError):
            value = "—"
        cells.append(f'<div class="ac-score-cell"><span>{e(label)}</span><b>{e(value)}</b></div>')
    return '<div class="ac-scores">' + "".join(cells) + "</div>"


def _candidate_card(clip: Clip, preset_key: str) -> str:
    preset = get_preset(preset_key)
    template = SUBTITLE_TEMPLATES.get(clip.template)
    chips = [
        badge(f"{_tc(clip.duration)} · {_clock(clip.start)} → {_clock(clip.end)}", "teal"),
        badge(clip.category or "general", "gray"),
    ]
    if clip.status == "exported":
        chips.append(clip_status_badge("exported"))
    elif clip.export_error:
        chips.append(clip_status_badge("failed"))
    if preset.template == clip.template:
        chips.append(badge(f"Plantilla {template.label if template else clip.template}", "purple"))
    if clip.framing_mode != "auto":
        chips.append(badge(f"Encuadre {FRAMING_LABELS.get(clip.framing_mode, clip.framing_mode)}", "blue"))
    if clip.zoom:
        chips.append(badge("Zoom suave", "amber"))
    if not clip.remove_silences:
        chips.append(badge("Conserva silencios", "gray"))
    keywords = "".join(f'<span class="ac-tag kw">{e(k)}</span>' for k in (clip.keywords or [])[:8])
    summary = clip.summary or clip.description or ""
    export_note = ""
    if clip.status == "exported" and clip.output_path:
        export_note = f'<div class="ac-export-file">Exportado: {e(Path(clip.output_path).name)}</div>'
    elif clip.export_error:
        export_note = f'<div class="ac-export-file" style="color:#ffb0bd">Error de exportación: {e(clip.export_error[:160])}</div>'
    return (
        '<div class="ac-cand">'
        '<div class="ac-cand-head">'
        f'<div class="ac-cand-index">{clip.idx + 1}</div>'
        f'<h4 class="ac-cand-title">{e(clip.title)}</h4>'
        f'<div class="ac-score"><div class="ac-score-num">{clip.composite_score:.1f}<small>/10</small></div>'
        '<div class="ac-score-label">Puntuación</div></div></div>'
        f'<div class="ac-cand-meta">{"".join(chips)}</div>'
        + (f'<p class="ac-cand-summary">{e(summary)}</p>' if summary else "")
        + _score_cells(clip.scores or {})
        + (f'<div class="ac-tags" style="margin-bottom:8px">{keywords}</div>' if keywords else "")
        + export_note
        + "</div>"
    )


def render_analysis(job: Job | None, clips: list[Clip]) -> str:
    if job is None:
        return empty_state(
            "🎯", "Ningún proyecto abierto",
            "Sube un video en «Nuevo proyecto» o selecciona un proyecto en el desplegable superior y pulsa «Abrir». "
            "Aquí verás el progreso real del análisis, la transcripción y los momentos candidatos.",
        )
    header = (
        '<div class="ac-section-title"><div><div class="ac-kicker">Análisis</div>'
        f"<h3>{e(job.filename)}</h3></div><div>{status_badge(job.status)} "
        f'{badge(get_preset(job.preset).label, "purple")}</div></div>'
    )
    out = [header]
    status = job.status
    if status in {"queued", "analyzing"}:
        out.append('<div class="ac-card">')
        out.append(progress_card(job.phase, job.message, job.progress, active=True))
        out.append(_pipeline_steps(job))
        out.append(
            '<p class="ac-hint">Fases: escenas con PySceneDetect → audio WAV 16 kHz → Faster-Whisper con timestamps por palabra → '
            f"selección de momentos con Ollama ({e(job.ollama_model)}) → validación Pydantic y ranking. "
            "Puedes cancelar en cualquier momento; los trabajos se procesan de uno en uno.</p></div>"
        )
        return "".join(out)

    if status == "failed":
        out.append(
            f'<div class="ac-card">{banner(job.error or job.message or "Error desconocido", "err", title="El análisis no se completó.")}'
            '<ul class="ac-notes">'
            "<li>Comprueba en Configuración que Ollama responde y que el modelo seleccionado está instalado (<code>ollama list</code>).</li>"
            "<li>Si el error menciona CUDA o cuDNN, cambia el dispositivo de transcripción a «CPU» o «Automático».</li>"
            "<li>Si el error menciona el modelo de Whisper, revisa la conexión a Internet en el primer uso o el espacio en disco.</li>"
            "<li>El detalle técnico completo está en <code>logs/app.log</code>. Corrige la causa y pulsa «Reintentar análisis».</li>"
            "</ul></div>"
        )
        return "".join(out)

    if status == "cancelled":
        out.append(
            '<div class="ac-card">'
            + banner("El trabajo fue cancelado por el usuario. No se generaron candidatos.", "warn", title="Trabajo cancelado.")
            + "</div>"
        )
        return "".join(out)

    # awaiting_review / export_queued / exporting / completed
    engine = job.analysis_engine or ""
    summary_chips = [
        _engine_badge(job),
        badge(f"Idioma detectado: {job.detected_language or '—'}", "blue"),
        badge(f"Video: {_tc(job.duration_seconds)}", "gray"),
        badge(f"Preset: {get_preset(job.preset).label}", "purple"),
        badge(f"{len(clips)} clip(s) candidato(s)", "teal"),
    ]
    info_rows = [
        ("Duración pedida", f"{job.min_duration:.0f}–{job.max_duration:.0f} s · hasta {job.clip_count} clips"),
        ("Transcripción", f"Faster-Whisper {job.whisper_model} · dispositivo {job.device} · idioma {job.language}"),
        ("Análisis", f"{job.ollama_model} · temperatura/configuración de Ollama en Configuración"),
        ("Creado", _fmt_date(job.created_at)),
        ("Análisis terminado", _fmt_date(job.updated_at)),
    ]
    if job.video_title:
        info_rows.insert(0, ("Título del video original", job.video_title))
    if job.analysis_path and Path(job.analysis_path).is_file():
        try:
            analysis = json.loads(Path(job.analysis_path).read_text(encoding="utf-8"))
            diag = analysis.get("diagnostics") or {}
            if diag.get("received") is not None:
                received = int(diag.get("received", 0) or 0)
                rejected_raw = diag.get("rejected", [])
                rejected = len(rejected_raw) if isinstance(rejected_raw, list) else int(rejected_raw or 0)
                info_rows.append(
                    ("Diagnóstico", f"{received} propuestas de la IA · {max(0, received - rejected)} ajustables a frases completas · "
                                    f"{rejected} descartadas · {int(diag.get('deduplicated', 0) or 0)} duplicadas · "
                                    f"{len(clips)} seleccionadas")
                )
            if analysis.get("transcription_cached"):
                info_rows.append(("Caché", "Transcripción reutilizada desde la caché del video"))
        except Exception:
            pass
    dl = "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in info_rows)
    summary = (
        '<div class="ac-card">'
        f'<div class="ac-tags" style="margin-bottom:10px">{"".join(summary_chips)}</div>'
    )
    message = job.message or ""
    if engine == "heuristic_fallback":
        summary += banner(message, "warn", title="Resultado sin IA:")
    elif status in {"awaiting_review"}:
        summary += banner(message, "ok", title="Análisis listo:")
    elif status == "completed":
        summary += banner("Proyecto exportado. Puedes revisar los clips abajo, volver a exportar otros o crear un proyecto nuevo.", "ok", title="Completado.")
    elif status in {"export_queued", "exporting"}:
        summary += banner("La exportación está en curso; puedes seguir revisando los candidatos.", "info")
    summary += f'<dl class="ac-kv" style="margin-top:12px">{dl}</dl>'
    timings = _timings_chips(job)
    if timings:
        summary += f'<div class="ac-tags" style="margin-top:10px">{timings}</div>'
    summary += "</div>"
    out.append(summary)

    if clips:
        cards = "".join(_candidate_card(clip, job.preset) for clip in clips)
        out.append(
            '<div class="ac-card" style="margin-top:14px"><div class="ac-section-title"><div>'
            '<div class="ac-kicker">Momentos candidatos</div>'
            f"<h3>{len(clips)} clip(s) propuestos para «{e(get_preset(job.preset).label)}»</h3>"
            '<p>Revisa las tarjetas y pulsa «Revisar clips en el editor» para ajustar título, tiempos, subtítulos y encuadre.</p>'
            f'</div></div><div class="ac-candidates">{cards}</div></div>'
        )
    else:
        out.append('<div class="ac-card" style="margin-top:14px">' + empty_state(
            "🔎", "Sin candidatos guardados", "Vuelve a analizar el video o ajusta la duración mínima/máxima."
        ) + "</div>")
    return "".join(out)


def render_transcript(transcript: dict[str, Any] | None, job: Job | None = None) -> str:
    if not transcript or not transcript.get("segments"):
        return empty_state(
            "📝", "Transcripción pendiente",
            "Cuando el análisis termine, aquí aparecerá el texto completo con marcas de tiempo generadas por Faster-Whisper.",
        )
    segments = transcript.get("segments") or []
    words_count = sum(len(seg.get("words") or []) for seg in segments)
    prob = float(transcript.get("language_probability") or 0.0)
    device = transcript.get("device") or "?"
    compute_type = transcript.get("compute_type") or "?"
    chips = [
        badge(f"Idioma: {transcript.get('language', '—')} ({prob:.0%})", "blue"),
        badge(f"Modelo: {transcript.get('model', '—')}", "purple"),
        badge(f"Dispositivo: {str(device).upper()} · {compute_type}", "teal"),
        badge(f"{len(segments)} segmentos · {words_count} palabras", "gray"),
    ]
    if transcript.get("cached"):
        chips.append(badge("Desde caché", "gray"))
    rows: list[str] = []
    for seg in segments:
        try:
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", 0.0))
        except (TypeError, ValueError):
            continue
        text = " ".join(str(seg.get("text") or "").split())
        if not text:
            continue
        rows.append(
            f'<div class="ac-seg"><div class="ac-seg-time">{_clock(start)} → {_clock(end)}</div>'
            f'<div class="ac-seg-text">{e(text)}</div></div>'
        )
    return (
        f'<div class="ac-transcript-meta">{"".join(chips)}</div>'
        f'<div class="ac-scroll">{"".join(rows)}</div>'
    )


# --------------------------------------------------------------------- editor
def render_editor_info(job: Job | None, clip: Clip | None) -> str:
    if job is None:
        return empty_state(
            "🎬", "Ningún proyecto abierto",
            "Abre un proyecto con clips analizados para editar sus momentos. Si acabas de crear uno, espera a que termine el análisis.",
        )
    if clip is None:
        if job.status in {"queued", "analyzing"}:
            return empty_state(
                "⏳", "El análisis sigue en curso",
                f"Fase actual: {job.phase} ({job.progress:.0f}%). Cuando termine, pulsa «Recargar clips» o el botón «Revisar clips en el editor» de la pestaña Análisis.",
            )
        return empty_state(
            "🗂", "Este proyecto no tiene clips",
            "Vuelve a la pestaña Análisis y pulsa «Reintentar análisis» para generar candidatos con la configuración actual.",
        )
    template = SUBTITLE_TEMPLATES.get(clip.template)
    framing = FRAMING_LABELS.get(clip.framing_mode, clip.framing_mode)
    title_source_label = {
        "video": "título del video original",
        "clip": "título del clip",
        "both": "video original + subtítulo del clip",
    }.get(getattr(clip, "title_source", "video"), "título del video original")
    title_state = f"sí ({title_source_label})" if getattr(clip, "show_title", True) else "no"
    rows = [
        ("Fuente", f"{job.filename} · {_tc(job.duration_seconds)} · {job.width}×{job.height}"),
        ("Título del video", job.video_title or "(sin definir — usará el título del clip)"),
        ("Recorte en origen", f"{_clock(clip.start)} → {_clock(clip.end)} ({_tc(clip.duration)})"),
        ("Puntuación IA", f"{clip.composite_score:.1f}/10 · categoría {clip.category}"),
        ("Plantilla", f"{template.label if template else clip.template}"),
        ("Encuadre", framing),
        ("Título en pantalla", title_state),
        ("Opciones", f"Zoom {'sí' if clip.zoom else 'no'} · eliminar silencios {'sí' if clip.remove_silences else 'no'} · {clip.words_per_caption} palabras/subtítulo"),
    ]
    if clip.output_path:
        rows.append(("Exportado", f"{Path(clip.output_path).name} · {_fmt_date(clip.updated_at)}"))
    dl = "".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in rows)
    out = [
        '<div class="ac-section-title" style="margin-bottom:8px"><div>'
        f'<div class="ac-kicker">Clip {clip.idx + 1}</div><h3>{e(clip.title)}</h3></div>'
        f"<div>{clip_status_badge(clip.status)}</div></div>",
        f'<dl class="ac-kv">{dl}</dl>',
    ]
    if clip.description:
        out.append(f'<div class="ac-desc-box"><strong>Descripción sugerida</strong>{e(clip.description)}</div>')
    elif clip.summary:
        out.append(f'<div class="ac-desc-box"><strong>Resumen</strong>{e(clip.summary)}</div>')
    if clip.export_error:
        out.append(banner(f"El último intento de exportación falló: {clip.export_error}", "err"))
    if clip.status == "exported":
        out.append(banner(
            "Este clip ya está exportado. Para editar sus tiempos o subtítulos, elimina primero su exportación en la pestaña «Exportaciones».",
            "info",
        ))
    elif clip.output_path:
        out.append(banner("Clip exportado previamente; puedes volver a renderizarlo o eliminarlo en «Exportaciones».", "info"))
    return "".join(out)


# -------------------------------------------------------------------- exports
def render_export_status(job: Job | None) -> str:
    if job is None:
        return empty_state(
            "📦", "Ningún proyecto abierto",
            "Abre un proyecto para seleccionar clips y exportarlos como videos verticales 1080×1920 con subtítulos y metadatos.",
        )
    header = (
        '<div class="ac-section-title"><div><div class="ac-kicker">Exportación</div>'
        f"<h3>{e(job.filename)}</h3></div><div>{status_badge(job.status)}</div></div>"
    )
    status = job.status
    if status in {"queued", "analyzing"}:
        return header + banner(
            "El análisis aún está en curso. Cuando termine podrás seleccionar los clips a exportar.", "info"
        )
    if status == "export_queued":
        return (
            header
            + '<div class="ac-card">' + progress_card(job.phase or "Exportación en cola", job.message, job.progress, active=True)
            + '<p class="ac-hint">El trabajo está en la cola local. La exportación se renderiza clip a clip en 1080×1920 con H.264 + AAC.</p></div>'
        )
    if status == "exporting":
        return (
            header
            + '<div class="ac-card">' + progress_card(job.phase or "Exportando", job.message, job.progress, active=True)
            + '<p class="ac-hint">Cada clip se renderiza en 1080×1920, se verifica con FFprobe y se guarda con su SRT, miniatura y metadatos en la carpeta del proyecto.</p></div>'
        )
    if status == "failed":
        return header + banner(job.error or job.message or "Error desconocido", "err", title="La exportación no se completó.")
    if status == "cancelled":
        return header + banner("La exportación fue cancelada. Los clips ya renderizados antes de cancelar permanecen exportados.", "warn")
    if status == "completed":
        kind = "warn" if job.phase == "Exportación completada con incidencias" else "ok"
        title = "Exportación completada con incidencias:" if kind == "warn" else "Exportación completada:"
        extra = ""
        if job.export_dir:
            extra = (
                '<dl class="ac-kv" style="margin-top:12px">'
                f'<dt>Carpeta</dt><dd class="ac-path">{e(job.export_dir)}</dd>'
                f"<dt>Cuándo</dt><dd>{_fmt_date(job.completed_at)}</dd>"
                f"<dt>Tiempo</dt><dd>{e(_timings_chips(job).replace('<span class=\"ac-badge gray\">', '').replace('</span>', ' · ').strip(' · ') or '—')}</dd></dl>"
            )
        return header + '<div class="ac-card">' + banner(job.message, kind, title=title) + extra + "</div>"
    # awaiting_review
    return header + banner(
        "El análisis está listo. Elige abajo los clips que quieres renderizar y pulsa «Renderizar seleccionados».",
        "ok" if job.analysis_engine and job.analysis_engine.startswith("ollama") else "info",
    )


def exported_clip_duration(clip: Clip) -> float:
    """Devuelve la duración final real del MP4 exportado leyendo su .metadata.json si existe."""
    if clip.output_path:
        meta = Path(clip.output_path).with_suffix(".metadata.json")
        if meta.is_file():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                value = float(data.get("output_duration") or 0.0)
                if value > 0:
                    return value
            except (OSError, ValueError, TypeError):
                pass
    return float(clip.duration or 0.0)


def transcript_file_list(job: Job | None) -> list[str]:
    """Devuelve los archivos descargables (.srt, .txt, .json) de la transcripción completa."""
    if not job or not job.transcript_path:
        return []
    base = Path(job.transcript_path)
    paths: list[str] = []
    for candidate in (base.with_suffix(".srt"), base.with_suffix(".txt"), base):
        if candidate.is_file():
            paths.append(str(candidate.resolve()))
    return paths


def render_export_gallery(job: Job | None, clips: list[Clip]) -> str:
    if job is None:
        return ""
    exported = [clip for clip in clips if clip.status == "exported" and clip.output_path]
    if not exported:
        return '<div class="ac-card">' + empty_state(
            "📦", "Todavía no hay clips exportados en este proyecto",
            "Marca los clips que quieras en la lista superior y pulsa «Renderizar seleccionados». Cada exportación crea su propia carpeta con MP4, SRT, miniatura y metadatos.",
        ) + "</div>"
    cards: list[str] = []
    for clip in exported:
        thumb_html = "9:16"
        if clip.thumbnail_path and Path(clip.thumbnail_path).is_file():
            thumb_html = f'<img src="{e(file_url(clip.thumbnail_path))}" alt="Miniatura de {e(clip.title)}" loading="lazy">'
        exists = Path(clip.output_path).is_file() if clip.output_path else False
        file_line = Path(clip.output_path).name if clip.output_path else "—"
        desc = (clip.description or clip.summary or "").strip()
        final_dur = exported_clip_duration(clip)
        cards.append(
            '<div class="ac-export">'
            f'<div class="ac-thumb">{thumb_html}</div>'
            "<div>"
            f'<div class="ac-export-title">{e(clip.title)}</div>'
            f'<div class="ac-export-meta">{badge(_tc(final_dur), "teal")} {badge("1080×1920", "purple")} '
            f'{badge(f"{clip.composite_score:.1f}/10", "gray")} {badge("MP4 + SRT", "green") if exists else badge("Archivo no encontrado", "red")}</div>'
            f'<div class="ac-export-meta" style="margin-top:5px">{e(desc[:150])}{"…" if len(desc) > 150 else ""}</div>'
            f'<div class="ac-export-file">{e(file_line)}</div>'
            "</div></div>"
        )
    return (
        '<div class="ac-card" style="margin-top:14px"><div class="ac-section-title"><div>'
        '<div class="ac-kicker">Resultados</div>'
        f"<h3>{len(exported)} clip(s) exportado(s)</h3>"
        "<p>Haz clic en un clip de la lista superior para descargar su MP4, SRT y metadatos.</p>"
        f'</div></div><div class="ac-exports">{"".join(cards)}</div></div>'
    )


def export_choices(clips: list[Clip]) -> list[tuple[str, str]]:
    choices: list[tuple[str, str]] = []
    for clip in clips:
        mark = "✓" if clip.status == "exported" else ("⚠" if clip.export_error else "•")
        label = f"{mark} Clip {clip.idx + 1}: {clip.title[:52]} · {_tc(clip.duration)} · {clip.composite_score:.1f}/10"
        choices.append((label, clip.id))
    return choices


def render_export_detail(job: Job | None, clip: Clip | None) -> str:
    if clip is None or job is None:
        return '<p class="ac-hint">Selecciona un clip exportado para ver su ficha y descargar sus archivos.</p>'
    desc = clip.description or clip.summary or ""
    hook = clip.hook or ""
    keywords = clip.keywords or []
    hashtags = " ".join("#" + "".join(ch for ch in k.replace(" ", "") if ch.isalnum() or ch == "_") for k in keywords[:10] if k.strip())
    out = [
        '<div class="ac-section-title" style="margin-bottom:8px"><div>'
        f'<div class="ac-kicker">Clip {clip.idx + 1} exportado</div><h3>{e(clip.title)}</h3></div>'
        f"{clip_status_badge(clip.status)}</div>",
    ]
    if hook:
        out.append(f'<p class="ac-hint" style="margin-bottom:8px"><strong style="color:#cbd6e8">Gancho:</strong> {e(hook)}</p>')
    if desc:
        out.append(f'<div class="ac-desc-box"><strong>Descripción</strong>{e(desc)}</div>')
    if hashtags:
        out.append(f'<div class="ac-desc-box"><strong>Hashtags sugeridos</strong>{e(hashtags)}</div>')
    files_rows = []
    final_dur = exported_clip_duration(clip)
    if abs(final_dur - float(clip.duration or 0.0)) > 0.1:
        files_rows.append(("Duración final", f"{_tc(final_dur)} (recorte original: {_tc(clip.duration)})"))
    else:
        files_rows.append(("Duración final", _tc(final_dur)))
    rendered_files_rows = [f'<dt>{e(k)}</dt><dd>{e(v)}</dd>' for k, v in files_rows]
    for label, path in (("Video MP4", clip.output_path), ("Subtítulos SRT", clip.srt_path), ("Miniatura", clip.thumbnail_path)):
        if path:
            exists = Path(path).is_file()
            rendered_files_rows.append(
                f'<dt>{e(label)}</dt><dd class="ac-path">{e(path)} '
                f'{"✓" if exists else "✗ (no encontrado)"}</dd>'
            )
    if rendered_files_rows:
        out.append(f'<dl class="ac-kv" style="margin-top:10px">{"".join(rendered_files_rows)}</dl>')
    out.append(
        '<p class="ac-hint">El MP4 es H.264 + AAC en 1080×1920 con los subtítulos incrustados; el SRT y el JSON de metadatos '
        "están en la misma carpeta de exportación.</p>"
    )
    return "".join(out)


def export_file_list(clip: Clip | None) -> list[str]:
    if not clip:
        return []
    paths: list[str] = []
    for raw in (clip.output_path, clip.srt_path, clip.thumbnail_path):
        if raw and Path(raw).is_file():
            paths.append(str(Path(raw).resolve()))
    if clip.output_path:
        meta = Path(clip.output_path).with_suffix(".metadata.json")
        if meta.is_file():
            paths.append(str(meta.resolve()))
    return paths


# ------------------------------------------------------------------ settings
def render_settings_status(text: str = "") -> str:
    return text


def preset_choices() -> list[tuple[str, str]]:
    return [(preset.label, key) for key, preset in PRESETS.items()]


def template_choices() -> list[tuple[str, str]]:
    return [(tpl.label, key) for key, tpl in SUBTITLE_TEMPLATES.items()]


def quality_choices() -> list[tuple[str, str]]:
    return [(profile.label, key) for key, profile in QUALITY_PROFILES.items()]


def whisper_choices() -> list[tuple[str, str]]:
    return [(WHISPER_LABELS.get(key, key), key) for key in WHISPER_MODELS]


def title_color_choices() -> list[tuple[str, str]]:
    return [(label, key) for key, (label, _hex) in TITLE_COLORS.items()]


def render_storage_usage(usage: dict[str, int]) -> str:
    labels = [
        ("cache", "Caché (audio / transcripciones / escenas)"),
        ("temp", "Archivos temporales de render"),
        ("previews", "Vistas previas"),
        ("uploads", "Videos originales"),
        ("clips", "Clips exportados"),
        ("models", "Modelos locales (Whisper / YuNet)"),
    ]
    rows = "".join(f"<dt>{e(label)}</dt><dd>{e(format_bytes(usage.get(key, 0)))}</dd>" for key, label in labels)
    cleanable = usage.get("cache", 0) + usage.get("temp", 0) + usage.get("previews", 0)
    return (
        f'<dl class="ac-kv">{rows}</dl>'
        f'<p class="ac-hint">Espacio recuperable al limpiar caché, temporales y vistas previas: '
        f"<strong>{e(format_bytes(cleanable))}</strong>. Nunca se borran proyectos con tareas activas, "
        "videos originales ni clips exportados.</p>"
    )


def render_clip_duration_hint(clip: Clip | None, words: Iterable[str] | None = None) -> str:
    if clip is None:
        return ""
    return badge(f"{clip.start:.2f}s → {clip.end:.2f}s · {_tc(clip.duration)}", "teal")
