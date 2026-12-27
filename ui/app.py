"""Interfaz Gradio de AI AutoClipper (dashboard, proyectos, análisis, editor, exportaciones y configuración)."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import gradio as gr
from pydantic import ValidationError

from config import (
    APP_NAME,
    APP_VERSION,
    LANGUAGES,
    PRESETS,
    AppSettings,
    get_preset,
)
from core.errors import AutoClipperError
from core.system_info import detect_hardware, query_ollama_models
from core.utils import format_seconds, read_json
from core.video_loader import validate_video
from database.db import Database
from database.models import Clip, Job, JobCreateOptions
from services.export_service import (
    FRAMING_CHOICES,
    build_export_zip,
    create_manual_clip,
    delete_export,
    load_clip_subtitles_text,
    open_in_file_manager,
    regenerate_metadata_for_clip,
    render_preview,
    reset_clip_subtitle_overrides,
    save_clip_subtitle_overrides,
    translate_clip_subtitles_with_ollama,
    update_clip_editor,
)
from services.job_queue import JobQueue
from services.video_service import (
    cleanup_storage,
    create_job,
    delete_job_everything,
    download_video_from_url,
    restart_analysis,
    storage_usage_summary,
)
from ui import renderers as R
from ui.styles import CSS, FORCE_DARK_JS, build_theme

logger = logging.getLogger(__name__)

TAB_IDS = ("dashboard", "new", "analysis", "editor", "exports", "settings")
STATUS_ICONS = {
    "queued": "◷", "analyzing": "◉", "awaiting_review": "✦", "export_queued": "◷",
    "exporting": "◉", "completed": "✓", "failed": "✕", "cancelled": "⊘",
}
FRAMING_USED_LABELS = {
    "rostro": "seguimiento de rostro",
    "blur": "fondo desenfocado",
    "centro": "recorte central",
    "vertical": "video vertical original escalado a 9:16",
}
TICK_NAMES = [
    "jobs_dd", "dashboard_html", "analysis_html", "transcript_html", "cancel_btn", "retry_btn",
    "export_status_html", "exports_gallery_html", "export_select", "export_btn", "exp_clip_dd",
    "exp_files", "exp_detail_html",
]
EDITOR_FIELD_NAMES = [
    "clip_dd", "edit_title", "edit_start", "edit_end", "edit_template", "edit_framing", "edit_words",
    "edit_zoom", "edit_remove_silences", "editor_info_html", "preview_video", "preview_msg", "current_clip",
    "edit_video_title", "edit_show_title", "edit_title_source",
]
PROCESSING = {"queued", "analyzing", "export_queued", "exporting"}
EXPORTING = {"export_queued", "exporting"}


# --------------------------------------------------------------------- helpers
def _pydantic_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", ()))
        parts.append(f"{loc}: {err.get('msg', 'inválido')}" if loc else str(err.get("msg", "inválido")))
    return "Revisa los campos: " + "; ".join(parts)


def _job_choices(jobs: list[Job]) -> list[tuple[str, str]]:
    choices: list[tuple[str, str]] = []
    for job in jobs:
        icon = STATUS_ICONS.get(job.status, "•")
        preset_label = get_preset(job.preset).label
        name = job.filename if len(job.filename) <= 42 else job.filename[:39] + "…"
        date = job.created_at[8:10] + "/" + job.created_at[5:7] if len(job.created_at) >= 10 else ""
        choices.append((f"{icon} {name} · {preset_label} · {date} · #{job.id[:4]}", job.id))
    return choices


def _editor_choices(clips: list[Clip]) -> list[tuple[str, str]]:
    choices: list[tuple[str, str]] = []
    for clip in clips:
        mark = "✓" if clip.status == "exported" else ("⚠" if clip.export_error else "•")
        title = clip.title if len(clip.title) <= 44 else clip.title[:41] + "…"
        choices.append((
            f"{mark} Clip {clip.idx + 1}: {title} · {format_seconds(clip.duration)} · {clip.composite_score:.1f}/10",
            clip.id,
        ))
    return choices


def _editor_sig(job: Job | None, clips: list[Clip]) -> str:
    if job is None:
        return "none"
    return (
        f"{job.id}|"
        + ",".join(f"{c.id}:{c.updated_at}:{c.status}:{int(c.show_title)}:{c.title_source}" for c in clips)
        + f"|{job.video_title}"
    )


def _editor_view(job: Job | None, clips: list[Clip], *, preferred: str | None = None, fallback: str | None = None) -> tuple:
    """Devuelve los valores de los controles del editor para el clip elegido."""
    by_id = {clip.id: clip for clip in clips}
    clip: Clip | None = None
    if preferred and preferred in by_id:
        clip = by_id[preferred]
    elif fallback and fallback in by_id:
        clip = by_id[fallback]
    elif clips:
        clip = clips[0]
    choices = _editor_choices(clips) if job is not None else []
    video_title = job.video_title if job is not None else ""
    if clip is None:
        return (
            gr.update(choices=choices, value=None), "", 0.0, 0.0, "moderno", "auto", 5, False, True,
            R.render_editor_info(job, None), None, "", None,
            video_title, True, "video",
        )
    preview = clip.preview_path if clip.preview_path and Path(clip.preview_path).is_file() else None
    return (
        gr.update(choices=choices, value=clip.id),
        clip.title, float(clip.start), float(clip.end), clip.template, clip.framing_mode,
        int(clip.words_per_caption), bool(clip.zoom), bool(clip.remove_silences),
        R.render_editor_info(job, clip), preview, "", clip.id,
        video_title, bool(clip.show_title), clip.title_source or "video",
    )


def _transcript_for(job: Job | None) -> dict[str, Any] | None:
    if job is None or not job.transcript_path:
        return None
    path = Path(job.transcript_path)
    if not path.is_file():
        return None
    try:
        data = read_json(path)
        return data if isinstance(data, dict) else None
    except Exception:
        logger.warning("No se pudo leer la transcripción %s", path, exc_info=True)
        return None


def _dash_sig(stats: dict[str, Any], jobs: list[Job]) -> tuple:
    recent = tuple(
        (j.id, j.status, int(j.progress // 10) if j.status in PROCESSING else 0, j.phase) for j in jobs[:8]
    )
    return tuple(sorted(stats.items())), recent


def _compute_tick(db: Database, hw_box: list, current_job: str | None, seen: dict[str, Any] | None) -> tuple:
    """Calcula qué partes de la UI cambiaron desde el último tick y devuelve sus actualizaciones."""
    seen = dict(seen or {})
    updates: dict[str, Any] = {}
    settings = db.get_settings()
    hw = hw_box[0]
    jobs = db.list_jobs(limit=40)
    stats = db.dashboard_stats()

    jobs_sig = tuple((j.id, j.status) for j in jobs)
    if jobs_sig != seen.get("jobs_sig"):
        seen["jobs_sig"] = jobs_sig
        updates["jobs_dd"] = gr.update(choices=_job_choices(jobs))

    dash_sig = _dash_sig(stats, jobs)
    if dash_sig != seen.get("dash_sig"):
        seen["dash_sig"] = dash_sig
        updates["dashboard_html"] = R.render_dashboard(stats, jobs, hw, settings)

    job = db.get_job(current_job) if current_job else None
    if job is None:
        if seen.get("job_key") != "none":
            seen["job_key"] = "none"
            seen["job_sig"] = None
            seen["choice_sig"] = None
            seen["exp_sig"] = None
            updates["analysis_html"] = R.render_analysis(None, [])
            updates["transcript_html"] = R.render_transcript(None)
            updates["export_status_html"] = R.render_export_status(None)
            updates["exports_gallery_html"] = R.render_export_gallery(None, [])
            updates["cancel_btn"] = gr.update(interactive=False)
            updates["retry_btn"] = gr.update(visible=False)
            updates["export_btn"] = gr.update(interactive=False)
            updates["export_select"] = gr.update(choices=[], value=[])
            updates["exp_clip_dd"] = gr.update(choices=[], value=None)
            updates["exp_files"] = gr.update(value=[])
            updates["exp_detail_html"] = R.render_export_detail(None, None)
        tuple_out = tuple(updates.get(name, gr.skip()) for name in TICK_NAMES) + (seen,)
        return tuple_out

    seen["job_key"] = job.id
    clips = db.get_clips(job.id)
    is_analysis = job.status in {"queued", "analyzing"}
    is_exporting = job.status in EXPORTING
    has_exported = any(c.status == "exported" and c.output_path for c in clips)

    # Incluye la firma de los clips: así la pestaña Análisis refleja al instante los títulos,
    # estados o ediciones guardadas desde el editor (y también la vista previa recién creada).
    clips_sig = tuple(
        (c.id, c.updated_at, c.status, c.title, c.template, c.framing_mode, c.zoom, c.remove_silences,
         c.words_per_caption, c.selected, bool(c.export_error), bool(c.output_path), c.composite_score)
        for c in clips
    )
    job_sig = (
        job.id, job.status, round(job.progress, 1), job.phase, job.message, job.error or "",
        job.updated_at, job.analysis_engine or "", len(clips), has_exported, clips_sig,
    )
    if job_sig != seen.get("job_sig"):
        seen["job_sig"] = job_sig
        updates["analysis_html"] = R.render_analysis(job, clips)
        updates["transcript_html"] = R.render_transcript(_transcript_for(job), job)
        updates["export_status_html"] = R.render_export_status(job)
        updates["exports_gallery_html"] = R.render_export_gallery(job, clips)
        updates["cancel_btn"] = gr.update(interactive=job.status in PROCESSING)
        retry_visible = job.status in {"failed", "cancelled"} or (
            job.status == "awaiting_review" and not has_exported
        )
        updates["retry_btn"] = gr.update(visible=retry_visible)
        can_export = bool(clips) and job.status not in PROCESSING
        updates["export_btn"] = gr.update(interactive=can_export)

    # Lista de clips para exportar: solo se reemplaza si cambian los propios clips
    # (para no borrar lo que el usuario acaba de marcar mientras el estado cambia).
    choice_pairs = R.export_choices(clips)
    choice_sig = tuple(choice_pairs)
    if choice_sig != seen.get("choice_sig"):
        seen["choice_sig"] = choice_sig
        if is_analysis:
            updates["export_select"] = gr.update(choices=[], value=[])
        else:
            updates["export_select"] = gr.update(
                choices=choice_pairs, value=[c.id for c in clips if c.selected]
            )

    # Clips exportados y descargas
    exported = [c for c in clips if c.status == "exported" and c.output_path]
    exp_sig = tuple(
        (c.id, c.title, c.status, c.output_path, c.srt_path, c.thumbnail_path, c.description) for c in exported
    )
    if exp_sig != seen.get("exp_sig") or seen.get("exp_job") != job.id:
        seen["exp_sig"] = exp_sig
        seen["exp_job"] = job.id
        exp_choices = [
            (f"Clip {c.idx + 1}: {c.title[:52]} · {format_seconds(R.exported_clip_duration(c))}", c.id) for c in exported
        ]
        chosen = seen.get("exp_chosen")
        if chosen not in {c.id for c in exported}:
            chosen = exported[0].id if exported else None
        seen["exp_chosen"] = chosen
        chosen_clip = next((c for c in exported if c.id == chosen), None)
        updates["exp_clip_dd"] = gr.update(choices=exp_choices, value=chosen)
        updates["exp_files"] = gr.update(value=R.export_file_list(chosen_clip))
        updates["exp_detail_html"] = R.render_export_detail(job, chosen_clip)

    return tuple(updates.get(name, gr.skip()) for name in TICK_NAMES) + (seen,)


# ======================================================================= build
def build_ui(db: Database, queue: JobQueue) -> gr.Blocks:
    settings = db.get_settings()
    hw = detect_hardware(settings)
    hw_box = [hw]  # mutable: se actualiza al re-diagnosticar o guardar configuración

    jobs = db.list_jobs(limit=40)
    stats = db.dashboard_stats()
    initial_seen = {
        "jobs_sig": tuple((j.id, j.status) for j in jobs),
        "dash_sig": _dash_sig(stats, jobs),
        "job_key": "none",
    }

    with gr.Blocks(title=f"{APP_NAME} · clips verticales con IA local", analytics_enabled=False) as demo:
        current_job = gr.State(None)
        seen_state = gr.State(initial_seen)
        current_clip = gr.State(None)
        editor_sig_state = gr.State("")

        # ------------------------------------------------------------------ topbar
        with gr.Row(elem_classes=["ac-topbar"]):
            gr.HTML(R.render_brand(), elem_classes=["ac-brand"])
            with gr.Column(elem_classes=["ac-project-picker"], scale=0, min_width=300):
                with gr.Row():
                    jobs_dd = gr.Dropdown(
                        choices=_job_choices(jobs), value=None, label="Proyecto (elige y pulsa Abrir)",
                        filterable=True, allow_custom_value=False, scale=4, min_width=220,
                        elem_id="ac-project-dd", container=False,
                    )
                    open_btn = gr.Button("Abrir", scale=1, min_width=72, elem_id="ac-project-open")
            new_btn = gr.Button("＋ Nuevo proyecto", elem_classes=["ac-primary"], scale=0, min_width=150)
        hardware_chip = gr.HTML(R.render_hardware_chip(hw, settings), elem_classes=["ac-hardware-chip"])

        with gr.Tabs(selected="dashboard", elem_id="ac-tabs") as tabs:
            # ============================================================ DASHBOARD
            with gr.Tab("Dashboard", id="dashboard"):
                dashboard_html = gr.HTML(R.render_dashboard(stats, jobs, hw, settings))

            # ======================================================== NUEVO PROYECTO
            with gr.Tab("Nuevo proyecto", id="new"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=320):
                        with gr.Column(elem_classes=["ac-card"]):
                            gr.HTML(
                                '<div class="ac-section-title"><div><div class="ac-kicker">Paso 1</div>'
                                "<h3>Sube tu video</h3><p>MP4, MOV, MKV, AVI, WebM y otros formatos compatibles con FFmpeg. "
                                "El archivo original no se modifica.</p></div></div>"
                            )
                            video_file = gr.File(
                                label="Video de entrada", file_count="single", type="filepath",
                                file_types=["video", ".m4v", ".mts", ".mpg", ".mpeg", ".flv", ".wmv"],
                                elem_id="ac-upload", height=230,
                            )
                            with gr.Accordion("O importar desde URL (yt-dlp)", open=False):
                                with gr.Row():
                                    url_input = gr.Textbox(
                                        label="URL del video (YouTube, etc.)",
                                        placeholder="https://...",
                                        scale=4,
                                    )
                                    url_btn = gr.Button("Descargar y preparar", scale=1, elem_classes=["ac-ghost"])
                                url_msg = gr.HTML("")
                            upload_info_html = gr.HTML(R.empty_state(
                                "📤", "Aún no has subido ningún video",
                                "Arrastra un video aquí o haz clic para seleccionarlo. Al cargarlo se leerán su duración, "
                                "resolución, FPS y códecs reales con FFprobe.",
                            ))
                        with gr.Column(elem_classes=["ac-card"]):
                            gr.HTML(
                                '<div class="ac-section-title"><div><div class="ac-kicker">Paso 2</div>'
                                "<h3>Preset de selección y edición</h3>"
                                "<p>Cada preset cambia las instrucciones y pesos de la IA, la plantilla de subtítulos, "
                                "el encuadre, el zoom y el recorte de silencios.</p></div></div>"
                            )
                            preset_dd = gr.Dropdown(
                                choices=R.preset_choices(), value=settings.default_preset,
                                label="Preset", elem_id="ac-new-preset",
                            )
                            preset_preview_html = gr.HTML(R.render_preset_preview(settings.default_preset))
                    with gr.Column(scale=5, min_width=320):
                        with gr.Column(elem_classes=["ac-card"]):
                            gr.HTML(
                                '<div class="ac-section-title"><div><div class="ac-kicker">Paso 3</div>'
                                "<h3>Parámetros del análisis</h3>"
                                "<p>Duración mínima 15 s · máxima 90 s · recomendado 30–60 s. La salida siempre es "
                                "vertical 9:16 (1080×1920).</p></div></div>"
                            )
                            with gr.Row():
                                min_dur = gr.Slider(15, 90, value=30, step=1, label="Duración mínima (s)")
                                max_dur = gr.Slider(15, 90, value=60, step=1, label="Duración máxima (s)")
                            video_title_input = gr.Textbox(
                                label="Título del video original (aparecerá centrado en los clips)",
                                max_length=80,
                                placeholder="Opcional: ej. Sobrevive en un supermercado por $1M (si lo dejas vacío, se detecta o genera con IA)",
                            )
                            with gr.Row():
                                clip_count = gr.Slider(1, 8, value=3, step=1, label="Cantidad de clips")
                                language_dd = gr.Dropdown(
                                    choices=[(label, key) for key, label in LANGUAGES.items()],
                                    value="auto", label="Idioma del audio y subtítulos",
                                )
                            with gr.Row():
                                quality_dd = gr.Dropdown(
                                    choices=R.quality_choices(), value=settings.export_quality,
                                    label="Calidad de exportación (1080×1920)",
                                )
                                whisper_dd = gr.Dropdown(
                                    choices=R.whisper_choices(), value=settings.whisper_model,
                                    label="Modelo de Whisper",
                                )
                            device_radio = gr.Radio(
                                choices=[("Automático (GPU si está operativa)", "auto"), ("GPU NVIDIA (CUDA)", "cuda"), ("CPU", "cpu")],
                                value=settings.device, label="Dispositivo de transcripción",
                            )
                            ollama_model_dd = gr.Dropdown(
                                choices=hw.ollama_models, value=settings.ollama_model,
                                allow_custom_value=True, label="Modelo de Ollama para seleccionar momentos",
                                info="Solo se listan los modelos instalados en tu Ollama. Puedes escribir otro nombre si lo tienes descargado.",
                            )
                            create_info_html = gr.HTML(R.render_create_info(settings))
                            create_btn = gr.Button("Analizar y generar clips", elem_classes=["ac-primary"], size="lg")
                            create_msg = gr.HTML("")

            # =============================================================== ANÁLISIS
            with gr.Tab("Análisis", id="analysis"):
                analysis_html = gr.HTML(R.render_analysis(None, []))
                with gr.Row():
                    goto_editor_btn = gr.Button("Revisar clips en el editor", elem_classes=["ac-primary"])
                    goto_exports_btn = gr.Button("Ir a Exportaciones", elem_classes=["ac-ghost"])
                    retry_btn = gr.Button("Reintentar análisis", visible=False)
                    cancel_btn = gr.Button("Cancelar trabajo", interactive=False, elem_classes=["ac-danger"])
                    delete_job_btn = gr.Button("Eliminar proyecto", elem_classes=["ac-danger"])
                with gr.Accordion("Transcripción completa (Faster-Whisper con timestamps por palabra)", open=False):
                    with gr.Row():
                        transcript_dl_btn = gr.Button("Preparar archivos descargables (.srt / .txt / .json)", elem_classes=["ac-ghost"], size="sm")
                    transcript_files = gr.File(label="Transcripción completa para descargar", file_count="multiple", interactive=False)
                    transcript_html = gr.HTML(R.render_transcript(None))

            # ================================================================ EDITOR
            with gr.Tab("Editor de clips", id="editor"):
                with gr.Row(elem_classes=["ac-editor-grid"]):
                    with gr.Column(scale=4, min_width=300):
                        with gr.Row():
                            clip_dd = gr.Dropdown(label="Clip a editar", choices=[], value=None, scale=4)
                            reload_clips_btn = gr.Button("Recargar clips", scale=1, elem_classes=["ac-ghost"])
                        with gr.Column(elem_classes=["ac-card"]):
                            editor_info_html = gr.HTML(R.render_editor_info(None, None))
                        preview_video = gr.Video(
                            label="Vista previa vertical (540×960, más rápida que la exportación final)",
                            interactive=False, height=480, elem_classes=["ac-preview-video"],
                        )
                        preview_msg = gr.HTML("")
                    with gr.Column(scale=5, min_width=320):
                        with gr.Column(elem_classes=["ac-card"]):
                            gr.HTML(
                                '<div class="ac-section-title"><div><div class="ac-kicker">Edición</div>'
                                "<h3>Ajusta el clip antes de exportar</h3>"
                                "<p>Los tiempos se ajustan a palabras completas para no cortar frases. "
                                "La exportación final se hace en 1080×1920 desde la pestaña Exportaciones.</p></div></div>"
                            )
                            edit_title = gr.Textbox(label="Título del clip", max_length=100, placeholder="Título atractivo y breve")
                            edit_video_title = gr.Textbox(
                                label="Título del video original (se centra en la parte superior del clip)",
                                max_length=80,
                                placeholder="Ej. Sobrevive en un supermercado por $1M",
                            )
                            with gr.Row():
                                edit_show_title = gr.Checkbox(label="Mostrar título centrado en el video", value=True)
                                edit_title_source = gr.Dropdown(
                                    choices=[
                                        ("Título del video original", "video"),
                                        ("Título del clip", "clip"),
                                        ("Ambos (video original + subtítulo del clip)", "both"),
                                    ],
                                    value="video",
                                    label="Texto del título en pantalla",
                                )
                            with gr.Row():
                                edit_start = gr.Number(label="Inicio en el video (s)", minimum=0, precision=2, step=0.1)
                                edit_end = gr.Number(label="Fin en el video (s)", minimum=0, precision=2, step=0.1)
                            with gr.Row():
                                edit_template = gr.Dropdown(choices=R.template_choices(), value="moderno", label="Plantilla de subtítulos")
                                edit_framing = gr.Dropdown(
                                    choices=[
                                        ("Automático (rostros → fondo desenfocado)", "auto"),
                                        ("Seguimiento de rostro", "rostro"),
                                        ("Centro", "centro"),
                                        ("Fondo desenfocado (pantalla completa)", "blur"),
                                    ],
                                    value="auto", label="Encuadre",
                                )
                            edit_words = gr.Slider(2, 8, value=5, step=1, label="Palabras por subtítulo")
                            with gr.Row():
                                edit_zoom = gr.Checkbox(label="Zoom dinámico suave", value=False)
                                edit_remove_silences = gr.Checkbox(label="Eliminar silencios largos", value=True)
                            with gr.Row():
                                save_clip_btn = gr.Button("Guardar cambios", elem_classes=["ac-primary"])
                                preview_btn = gr.Button("Vista previa")
                                regen_btn = gr.Button("Regenerar título con IA", elem_classes=["ac-ghost"])
                            edit_msg = gr.HTML("")
                            gr.HTML(
                                '<p class="ac-hint">«Vista previa» guarda los cambios y renderiza un MP4 de prueba en 540×960. '
                                "«Regenerar título con IA» pide a Ollama un título, descripción, gancho y keywords nuevos. "
                                "El encuadre automático detecta rostros con OpenCV y, si no son fiables, usa fondo desenfocado "
                                "para no perder contenido (ideal para gaming o tutoriales).</p>"
                            )
                        with gr.Accordion("Editar o traducir texto de subtítulos", open=False):
                            gr.HTML(
                                '<p class="ac-hint">Corrige palabras mal transcritas o traduce los subtítulos de este clip '
                                'sin alterar la transcripción original. Mantén el formato <code>ID | texto</code> en cada línea.</p>'
                            )
                            with gr.Row():
                                sub_load_btn = gr.Button("Cargar texto actual", elem_classes=["ac-ghost"], size="sm")
                                sub_reset_btn = gr.Button("Restaurar originales", elem_classes=["ac-ghost"], size="sm")
                            sub_editor_box = gr.Textbox(
                                label="Segmentos del clip (ID | texto)",
                                lines=8,
                                placeholder="Pulsa «Cargar texto actual» para editar los subtítulos de este clip…",
                            )
                            with gr.Row():
                                sub_save_btn = gr.Button("Guardar subtítulos", elem_classes=["ac-primary"], size="sm")
                                sub_lang_dd = gr.Dropdown(
                                    choices=[(label, key) for key, label in LANGUAGES.items() if key != "auto"],
                                    value="es", label="Traducir a", scale=1, container=False,
                                )
                                sub_translate_btn = gr.Button("Traducir con Ollama", elem_classes=["ac-ghost"], size="sm")
                            sub_msg = gr.HTML("")
                        with gr.Accordion("＋ Crear clip manual (sin IA)", open=False):
                            with gr.Row():
                                manual_start = gr.Number(label="Inicio (s)", minimum=0, precision=2, step=0.5, value=0.0)
                                manual_end = gr.Number(label="Fin (s)", minimum=1, precision=2, step=0.5, value=30.0)
                            manual_title = gr.Textbox(label="Título del nuevo clip", max_length=100, placeholder="Ej. Mejor momento del video")
                            manual_add_btn = gr.Button("Añadir clip manual", elem_classes=["ac-ghost"])
                            manual_msg = gr.HTML("")

            # =========================================================== EXPORTACIONES
            with gr.Tab("Exportaciones", id="exports"):
                export_status_html = gr.HTML(R.render_export_status(None))
                with gr.Column(elem_classes=["ac-card"]):
                    gr.HTML(
                        '<div class="ac-section-title"><div><div class="ac-kicker">Selección</div>'
                        "<h3>Clips a renderizar</h3>"
                        "<p>Salida por clip: MP4 vertical 1080×1920 (H.264 + AAC), subtítulos incrustados, SRT independiente, "
                        "miniatura, título, descripción y JSON de metadatos en una carpeta por proyecto.</p></div></div>"
                    )
                    export_select = gr.CheckboxGroup(
                        choices=[], value=[], label="Marca los clips que quieres exportar", elem_classes=["ac-check-list"]
                    )
                    with gr.Row():
                        export_btn = gr.Button("Renderizar seleccionados", elem_classes=["ac-primary"], interactive=False)
                        zip_btn = gr.Button("Descargar todo en ZIP", elem_classes=["ac-ghost"])
                        open_folder_btn = gr.Button("Abrir carpeta de exportación", elem_classes=["ac-ghost"])
                    zip_file = gr.File(label="Paquete ZIP listo para descargar", file_count="single", interactive=False, visible=False)
                    gr.HTML(
                        '<p class="ac-hint">Al exportar se aplica a cada clip su plantilla, encuadre, zoom y recorte de silencios. '
                        "Los clips exportados quedan bloqueados para edición hasta que elimines su exportación.</p>"
                    )
                exports_gallery_html = gr.HTML(R.render_export_gallery(None, []))
                with gr.Column(elem_classes=["ac-card"]):
                    gr.HTML(
                        '<div class="ac-section-title"><div><div class="ac-kicker">Descargas y publicación</div>'
                        "<h3>Archivos del clip exportado</h3>"
                        "<p>Elige un clip exportado para descargar su MP4, SRT, miniatura y metadatos, o copiar su descripción.</p></div></div>"
                    )
                    exp_clip_dd = gr.Dropdown(label="Clip exportado", choices=[], value=None)
                    exp_files = gr.File(label="Archivos listos para descargar", file_count="multiple", interactive=False)
                    exp_detail_html = gr.HTML(R.render_export_detail(None, None))
                    with gr.Row():
                        delete_export_btn = gr.Button("Eliminar exportación del clip seleccionado", elem_classes=["ac-danger"])

            # ============================================================ CONFIGURACIÓN
            with gr.Tab("Configuración", id="settings"):
                with gr.Column(elem_classes=["ac-card"]):
                    settings_hw_html = gr.HTML(R.render_hardware_diagnostics(hw, settings))
                    refresh_hw_btn = gr.Button("Volver a diagnosticar", elem_classes=["ac-ghost"], size="sm")
                with gr.Row(equal_height=False):
                    with gr.Column(elem_classes=["ac-card"], scale=1, min_width=320):
                        gr.HTML(
                            '<div class="ac-section-title"><div><div class="ac-kicker">IA local</div>'
                            "<h3>Ollama</h3><p>Conexión y modelo usados para seleccionar los momentos del video.</p></div></div>"
                        )
                        set_ollama_url = gr.Textbox(label="URL de Ollama", value=settings.ollama_url, placeholder="http://127.0.0.1:11434")
                        set_ollama_model = gr.Dropdown(
                            choices=hw.ollama_models, value=settings.ollama_model, allow_custom_value=True,
                            label="Modelo por defecto para nuevos proyectos",
                        )
                        set_ollama_timeout = gr.Slider(60, 1800, value=settings.ollama_timeout, step=30, label="Tiempo máximo por petición (s)")
                        set_ollama_temp = gr.Slider(0.0, 1.0, value=settings.ollama_temperature, step=0.05, label="Temperatura (menor = más determinista)")
                        set_ollama_ctx = gr.Dropdown(
                            choices=[("4096 tokens (mínimo)", "4096"), ("8192 tokens", "8192"), ("16384 tokens (recomendado)", "16384"),
                                     ("32768 tokens", "32768"), ("65536 tokens", "65536")],
                            value=str(settings.ollama_num_ctx), label="Ventana de contexto (num_ctx)",
                        )
                        set_metadata_lang = gr.Dropdown(
                            choices=[("Igual que el idioma del audio", "auto")] + [(label, key) for key, label in LANGUAGES.items() if key != "auto"],
                            value=settings.metadata_language, label="Idioma de títulos, hooks y descripciones",
                        )
                        test_ollama_btn = gr.Button("Probar conexión con Ollama", elem_classes=["ac-ghost"])
                    with gr.Column(elem_classes=["ac-card"], scale=1, min_width=320):
                        gr.HTML(
                            '<div class="ac-section-title"><div><div class="ac-kicker">Voz</div>'
                            "<h3>Transcripción (Faster-Whisper)</h3>"
                            "<p>Modelos locales: se descargan una sola vez a storage/models/whisper si no están en caché.</p></div></div>"
                        )
                        set_device = gr.Radio(
                            choices=[("Automático (GPU si está operativa, si no CPU)", "auto"), ("GPU NVIDIA (CUDA)", "cuda"), ("CPU", "cpu")],
                            value=settings.device, label="Dispositivo por defecto",
                        )
                        set_whisper_model = gr.Dropdown(choices=R.whisper_choices(), value=settings.whisper_model, label="Modelo de Whisper por defecto")
                        set_compute_type = gr.Dropdown(
                            choices=[("Automático (float16 en GPU, int8 en CPU)", "auto"), ("float16", "float16"),
                                     ("int8_float16", "int8_float16"), ("int8", "int8"), ("float32", "float32")],
                            value=settings.whisper_compute_type, label="Precisión de cálculo (compute_type)",
                        )
                        gr.HTML(
                            '<p class="ac-hint">Si eliges «GPU NVIDIA» y faltan librerías CUDA (por ejemplo <code>libcublas.so.12</code>), '
                            "el trabajo fallará con un mensaje claro; en modo Automático se reintenta en CPU y se indica en el resultado. "
                            "En CPU, <code>small</code> con <code>int8</code> es una buena relación precisión/velocidad.</p>"
                        )
                with gr.Row(equal_height=False):
                    with gr.Column(elem_classes=["ac-card"], scale=1, min_width=320):
                        gr.HTML(
                            '<div class="ac-section-title"><div><div class="ac-kicker">Salida</div>'
                            "<h3>Exportación y edición</h3></div></div>"
                        )
                        set_export_quality = gr.Dropdown(choices=R.quality_choices(), value=settings.export_quality, label="Calidad de exportación por defecto")
                        set_export_encoder = gr.Dropdown(
                            choices=[("Automático (NVENC si está disponible; x264 para calidad alta)", "auto"),
                                     ("libx264 (CPU, máxima compatibilidad)", "libx264"),
                                     ("h264_nvenc (GPU NVIDIA)", "h264_nvenc")],
                            value=settings.export_encoder, label="Codificador de video",
                        )
                        set_export_dir = gr.Textbox(label="Carpeta de exportación", value=settings.export_dir, info="Se crea una subcarpeta por proyecto. Si cambias la ruta, se aplica a las siguientes exportaciones.")
                        set_default_preset = gr.Dropdown(choices=R.preset_choices(), value=settings.default_preset, label="Preset por defecto para nuevos proyectos")
                        set_face_fps = gr.Slider(0.5, 6.0, value=settings.face_sample_fps, step=0.5, label="Muestreo para detección de rostros (fotogramas/s)")
                        set_silence_min = gr.Slider(0.4, 3.0, value=settings.silence_min_duration, step=0.1, label="Silencio mínimo para recortar (s)")
                        with gr.Row():
                            set_progress_bar = gr.Checkbox(label="Barra de progreso visual", value=settings.progress_bar)
                            set_title_fade = gr.Checkbox(label="Animación fade (título y subtítulos)", value=settings.title_fade)
                        with gr.Row():
                            set_title_color = gr.Dropdown(choices=R.title_color_choices(), value=settings.title_color, label="Color del título")
                            set_title_position = gr.Dropdown(
                                choices=[("Automática (centrada)", "auto"), ("Alta (zona superior)", "alto"), ("Baja (más cerca del video)", "bajo")],
                                value=settings.title_position, label="Posición vertical del título",
                            )
                        set_watermark_path = gr.Textbox(
                            label="Logo / marca de agua (opcional, ruta PNG/JPG)",
                            value=settings.watermark_path,
                            placeholder="Ej. assets/logo.png (dejar vacío para no mostrar)",
                        )
                        with gr.Row():
                            set_bg_music_path = gr.Textbox(
                                label="Música de fondo opcional (ruta MP3/WAV/M4A)",
                                value=settings.bg_music_path,
                                placeholder="Ej. assets/musica.mp3 (con ducking automático bajo la voz)",
                                scale=3,
                            )
                            set_bg_music_vol = gr.Slider(
                                0.0, 0.6, value=settings.bg_music_volume, step=0.02, label="Volumen música", scale=1
                            )
                    with gr.Column(elem_classes=["ac-card"], scale=1, min_width=320):
                        gr.HTML(
                            '<div class="ac-section-title"><div><div class="ac-kicker">Análisis</div>'
                            "<h3>Opciones del pipeline</h3></div></div>"
                        )
                        set_scene_detection = gr.Checkbox(label="Detectar escenas con PySceneDetect (ayuda a alinear cortes)", value=settings.scene_detection)
                        set_heuristic_fallback = gr.Checkbox(
                            label="Permitir selección heurística de emergencia si Ollama falla (se etiqueta claramente como SIN IA)",
                            value=settings.allow_heuristic_fallback,
                        )
                        set_max_upload = gr.Number(label="Tamaño máximo de video (MB)", value=settings.max_upload_mb, minimum=50, maximum=32768, precision=0, step=64)
                        gr.HTML(
                            '<p class="ac-hint">Con la selección heurística desactivada (recomendado), si Ollama no responde el análisis falla '
                            "con un mensaje claro en lugar de devolver resultados sin IA. La caché de audio, transcripción y escenas se guarda "
                            "por hash SHA-256 del video en <code>storage/cache</code>.</p>"
                        )
                with gr.Row():
                    save_settings_btn = gr.Button("Guardar configuración", elem_classes=["ac-primary"])
                settings_msg = gr.HTML("")
                with gr.Column(elem_classes=["ac-card"]):
                    gr.HTML(
                        '<div class="ac-section-title"><div><div class="ac-kicker">Mantenimiento</div>'
                        "<h3>Almacenamiento local</h3></div></div>"
                    )
                    storage_html = gr.HTML(R.render_storage_usage(storage_usage_summary()))
                    with gr.Row():
                        refresh_storage_btn = gr.Button("Actualizar uso", elem_classes=["ac-ghost"], size="sm")
                        cleanup_storage_btn = gr.Button("Limpiar caché, temporales y previews", elem_classes=["ac-danger"], size="sm")
                    storage_msg = gr.HTML("")

        # ------------------------------------------------------------------ timer
        timer = gr.Timer(value=1.2, active=True)

        # ============================================================ EVENT HANDLERS
        # ---- referencias a componentes para outputs
        tick_outputs = [
            jobs_dd, dashboard_html, analysis_html, transcript_html, cancel_btn, retry_btn,
            export_status_html, exports_gallery_html, export_select, export_btn, exp_clip_dd,
            exp_files, exp_detail_html, seen_state,
        ]
        editor_field_outputs = [
            clip_dd, edit_title, edit_start, edit_end, edit_template, edit_framing, edit_words,
            edit_zoom, edit_remove_silences, editor_info_html, preview_video, preview_msg, current_clip,
            edit_video_title, edit_show_title, edit_title_source,
        ]

        # ---- timer
        def on_tick(job_id, seen):
            return _compute_tick(db, hw_box, job_id, seen)

        timer.tick(fn=on_tick, inputs=[current_job, seen_state], outputs=tick_outputs, queue=False, show_progress="hidden", api_visibility="private")

        # ---- topbar
        def on_new_tab():
            return gr.Tabs(selected="new")

        new_btn.click(fn=on_new_tab, inputs=None, outputs=[tabs], queue=False, show_progress="hidden")

        def on_open_project(pick):
            if not pick:
                gr.Warning("Elige un proyecto en el desplegable y pulsa «Abrir».")
                return tuple(gr.skip() for _ in range(2 + len(TICK_NAMES) + 1))
            job = db.get_job(pick)
            if not job:
                gr.Warning("El proyecto seleccionado ya no existe.")
                return tuple(gr.skip() for _ in range(2 + len(TICK_NAMES) + 1))
            values = _compute_tick(db, hw_box, job.id, {})
            return (gr.Tabs(selected="analysis"), job.id, *values)

        open_btn.click(fn=on_open_project, inputs=[jobs_dd], outputs=[tabs, current_job, *tick_outputs], show_progress="hidden")

        # ---- nuevo proyecto
        def on_inspect(file_path):
            if not file_path:
                return R.empty_state(
                    "📤", "Aún no has subido ningún video",
                    "Arrastra un video aquí o haz clic para seleccionarlo. Al cargarlo se leerán su duración, resolución, FPS y códecs reales con FFprobe.",
                )
            try:
                info = validate_video(str(file_path), max_upload_mb=db.get_settings().max_upload_mb)
                return R.render_video_info(info)
            except AutoClipperError as exc:
                return R.message_html(str(exc), "err", title="Video no válido.")
            except Exception as exc:
                logger.exception("Error inspeccionando video")
                return R.message_html(f"No se pudo inspeccionar el video: {exc}", "err", title="Error inesperado.")

        video_file.change(fn=on_inspect, inputs=[video_file], outputs=[upload_info_html], show_progress="hidden")

        def on_import_url(url):
            try:
                downloaded, real_title = download_video_from_url(url)
                info = validate_video(str(downloaded), max_upload_mb=db.get_settings().max_upload_mb)
                msg = R.message_html(
                    f"Video descargado: {downloaded.name}" + (f" · Título detectado: {real_title}" if real_title else ""),
                    "ok", title="Importación lista.",
                )
                return str(downloaded), (real_title or gr.skip()), R.render_video_info(info), msg
            except AutoClipperError as exc:
                return gr.skip(), gr.skip(), gr.skip(), R.message_html(str(exc), "err", title="No se pudo importar.")
            except Exception as exc:
                logger.exception("Error importando URL")
                return gr.skip(), gr.skip(), gr.skip(), R.message_html(f"Error inesperado: {exc}", "err")

        url_btn.click(
            fn=on_import_url,
            inputs=[url_input],
            outputs=[video_file, video_title_input, upload_info_html, url_msg],
        )

        def on_preset_change(preset):
            return R.render_preset_preview(preset or "general")

        preset_dd.change(fn=on_preset_change, inputs=[preset_dd], outputs=[preset_preview_html], show_progress="hidden")

        def on_create_job(
            file_path, preset, min_d, max_d, count, language, quality, whisper, device, ollama_model, seen, video_title=""
        ):
            skip_all = tuple(gr.skip() for _ in range(3 + len(TICK_NAMES) + 1))
            try:
                if not file_path:
                    raise AutoClipperError("Primero sube un archivo de video en «Nuevo proyecto».")
                if float(min_d) > float(max_d):
                    raise AutoClipperError("La duración mínima no puede ser mayor que la duración máxima.")
                options = JobCreateOptions(
                    preset=preset, min_duration=float(min_d), max_duration=float(max_d), clip_count=int(count),
                    whisper_model=whisper, ollama_model=(ollama_model or "").strip(), language=language,
                    output_quality=quality, device=device, use_scene_detection=db.get_settings().scene_detection,
                    video_title=(video_title or "").strip(),
                )
                job, duplicated = create_job(db, str(file_path), options, db.get_settings())
                if not duplicated:
                    queue.enqueue_analysis(job.id)
                    msg = R.message_html(
                        f"Proyecto #{job.id[:4]} creado para «{job.filename}». Análisis en cola: Whisper «{job.whisper_model}» "
                        f"(dispositivo {job.device}) y Ollama «{job.ollama_model}». Puedes seguir el progreso en esta pestaña.",
                        "ok", title="Análisis iniciado.",
                    )
                else:
                    msg = R.message_html(
                        "Ya existía un trabajo activo con este mismo video y configuración; se abrió ese proyecto en lugar de duplicarlo.",
                        "info", title="Proyecto existente.",
                    )
            except ValidationError as exc:
                return (gr.skip(), gr.skip(), R.message_html(_pydantic_error(exc), "err", title="Configuración inválida."), *skip_all[3:])
            except AutoClipperError as exc:
                return (gr.skip(), gr.skip(), R.message_html(str(exc), "err", title="No se pudo crear el proyecto."), *skip_all[3:])
            except Exception as exc:
                logger.exception("Error creando proyecto")
                return (gr.skip(), gr.skip(), R.message_html(f"Error inesperado: {exc}", "err", title="No se pudo crear el proyecto."), *skip_all[3:])
            values = _compute_tick(db, hw_box, job.id, {})
            return (gr.Tabs(selected="analysis"), job.id, msg, *values)

        create_btn.click(
            fn=on_create_job,
            inputs=[video_file, preset_dd, min_dur, max_dur, clip_count, language_dd, quality_dd, whisper_dd, device_radio, ollama_model_dd, seen_state, video_title_input],
            outputs=[tabs, current_job, create_msg, *tick_outputs],
        )

        # ---- análisis: cancelar / reintentar / navegación
        def on_cancel(job_id):
            if not job_id:
                gr.Warning("No hay ningún proyecto activo.")
                return
            job = db.get_job(job_id)
            if not job:
                gr.Warning("El proyecto ya no existe.")
                return
            if job.status not in PROCESSING:
                gr.Info("Este proyecto no tiene ninguna tarea en curso que cancelar.")
                return
            if queue.cancel(job_id):
                gr.Info("Cancelación solicitada. El trabajo se detendrá en cuanto sea seguro (FFmpeg/Whisper/Ollama).")
            else:
                gr.Warning("No se pudo cancelar el trabajo.")

        cancel_btn.click(fn=on_cancel, inputs=[current_job], outputs=None, show_progress="hidden")

        def on_retry(job_id):
            skip = tuple(gr.skip() for _ in range(len(TICK_NAMES) + 1))
            if not job_id:
                gr.Warning("No hay ningún proyecto activo.")
                return skip
            try:
                job = restart_analysis(db, job_id)
                queue.enqueue_analysis(job.id)
                gr.Info("Análisis reencolado.")
            except AutoClipperError as exc:
                gr.Warning(str(exc))
                return skip
            except Exception as exc:
                logger.exception("Error reencolando análisis")
                gr.Warning(f"Error inesperado: {exc}")
                return skip
            return _compute_tick(db, hw_box, job.id, {})

        retry_btn.click(fn=on_retry, inputs=[current_job], outputs=tick_outputs, show_progress="hidden")

        def on_goto_exports():
            return gr.Tabs(selected="exports")

        goto_exports_btn.click(fn=on_goto_exports, inputs=None, outputs=[tabs], queue=False, show_progress="hidden")

        def on_delete_job(job_id):
            skip = (gr.skip(), gr.skip(), *tuple(gr.skip() for _ in range(len(TICK_NAMES) + 1)))
            if not job_id:
                gr.Warning("No hay ningún proyecto abierto para eliminar.")
                return skip
            job = db.get_job(job_id)
            if not job:
                gr.Warning("El proyecto ya no existe.")
                return skip
            if job.status in PROCESSING:
                gr.Warning("Este proyecto tiene una tarea en curso; cancélala o espera a que termine antes de eliminarlo.")
                return skip
            try:
                delete_job_everything(db, job_id)
            except AutoClipperError as exc:
                gr.Warning(str(exc))
                return skip
            except Exception as exc:
                logger.exception("Error eliminando proyecto")
                gr.Warning(f"Error inesperado al eliminar el proyecto: {exc}")
                return skip
            gr.Info(f"Proyecto «{job.filename}» y sus archivos eliminados.")
            values = _compute_tick(db, hw_box, None, {})
            return (gr.Tabs(selected="dashboard"), None, *values)

        delete_job_btn.click(fn=on_delete_job, inputs=[current_job], outputs=[tabs, current_job, *tick_outputs], show_progress="hidden")

        def on_prepare_transcript_files(job_id):
            if not job_id:
                gr.Warning("Abre un proyecto primero.")
                return gr.update(value=[])
            job = db.get_job(job_id)
            files = R.transcript_file_list(job)
            if not files:
                gr.Info("Este proyecto todavía no tiene archivos de transcripción disponibles.")
            return gr.update(value=files)

        transcript_dl_btn.click(fn=on_prepare_transcript_files, inputs=[current_job], outputs=[transcript_files], show_progress="hidden")

        # ---- editor
        def on_goto_editor(job_id, clip_state):
            skips = tuple(gr.skip() for _ in range(1 + len(EDITOR_FIELD_NAMES) + 1))
            if not job_id:
                gr.Warning("Abre o crea un proyecto primero.")
                return skips
            job = db.get_job(job_id)
            if not job:
                gr.Warning("El proyecto ya no existe.")
                return skips
            clips = db.get_clips(job.id)
            if not clips:
                gr.Info("El proyecto aún no tiene clips: espera a que termine el análisis y vuelve a intentarlo.")
            payload = _editor_view(job, clips, preferred=None, fallback=clip_state)
            return (gr.Tabs(selected="editor"), *payload, _editor_sig(job, clips))

        goto_editor_btn.click(
            fn=on_goto_editor, inputs=[current_job, current_clip],
            outputs=[tabs, *editor_field_outputs, editor_sig_state],
        )

        def on_editor_tab_select(evt: gr.SelectData, job_id, clip_state, loaded_sig):
            skips = tuple(gr.skip() for _ in range(len(EDITOR_FIELD_NAMES) + 1))
            value = getattr(evt, "value", None)
            if value not in {"editor", "Editor de clips"}:
                return skips
            if not job_id:
                return skips
            job = db.get_job(job_id)
            if not job:
                return skips
            clips = db.get_clips(job.id)
            sig = _editor_sig(job, clips)
            if sig == loaded_sig:
                return skips
            payload = _editor_view(job, clips, preferred=None, fallback=clip_state)
            return (*payload, sig)

        tabs.select(fn=on_editor_tab_select, inputs=[current_job, current_clip, editor_sig_state],
                    outputs=[*editor_field_outputs, editor_sig_state], queue=False, show_progress="hidden")

        def on_reload_clips(job_id, clip_state):
            skips = tuple(gr.skip() for _ in range(len(EDITOR_FIELD_NAMES) + 1))
            if not job_id:
                gr.Warning("No hay ningún proyecto activo.")
                return skips
            job = db.get_job(job_id)
            if not job:
                gr.Warning("El proyecto ya no existe.")
                return skips
            clips = db.get_clips(job.id)
            if not clips:
                gr.Info("Este proyecto todavía no tiene clips. Espera a que termine el análisis.")
            payload = _editor_view(job, clips, preferred=clip_state, fallback=None)
            return (*payload, _editor_sig(job, clips))

        reload_clips_btn.click(fn=on_reload_clips, inputs=[current_job, current_clip],
                               outputs=[*editor_field_outputs, editor_sig_state], show_progress="hidden")

        def on_clip_selected(clip_id, job_id):
            skips = tuple(gr.skip() for _ in range(15))
            if not clip_id or not job_id:
                return skips
            clip = db.get_clip(clip_id)
            job = db.get_job(job_id)
            if not clip or not job or clip.job_id != job.id:
                return skips
            preview = clip.preview_path if clip.preview_path and Path(clip.preview_path).is_file() else None
            return (
                clip.title, float(clip.start), float(clip.end), clip.template, clip.framing_mode,
                int(clip.words_per_caption), bool(clip.zoom), bool(clip.remove_silences),
                R.render_editor_info(job, clip), preview, "", clip.id,
                job.video_title, bool(clip.show_title), clip.title_source or "video",
            )

        clip_dd.change(
            fn=on_clip_selected, inputs=[clip_dd, current_job],
            outputs=[edit_title, edit_start, edit_end, edit_template, edit_framing, edit_words,
                     edit_zoom, edit_remove_silences, editor_info_html, preview_video, preview_msg, current_clip,
                     edit_video_title, edit_show_title, edit_title_source],
            show_progress="hidden",
        )

        def _save_from_inputs(
            job_id, clip_id, title, start, end, template, framing, words, zoom, remove_silences,
            video_title=None, show_title=True, title_source="video",
        ):
            try:
                if not job_id or not clip_id:
                    raise AutoClipperError("Selecciona un clip del proyecto antes de guardar.")
                clip = update_clip_editor(
                    db, clip_id, title=title or "", start=float(start or 0.0), end=float(end or 0.0),
                    template=template, framing_mode=framing, zoom=bool(zoom), remove_silences=bool(remove_silences),
                    words_per_caption=int(words), show_title=bool(show_title), title_source=title_source,
                    video_title=video_title,
                )
                return clip, ""
            except AutoClipperError as exc:
                return None, str(exc)
            except Exception as exc:
                logger.exception("Error guardando clip")
                return None, f"Error inesperado al guardar: {exc}"

        clip_edit_inputs = [current_job, current_clip, edit_title, edit_start, edit_end, edit_template,
                            edit_framing, edit_words, edit_zoom, edit_remove_silences,
                            edit_video_title, edit_show_title, edit_title_source]

        def on_save_clip(*args):
            clip, error = _save_from_inputs(*args)
            if error or clip is None:
                return (R.message_html(error or "No se pudo guardar.", "err", title="No se pudo guardar el clip."),
                        gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip())
            job = db.get_job(clip.job_id)
            clips = db.get_clips(clip.job_id)
            return (
                R.message_html("Cambios guardados. Pulsa «Vista previa» para renderizar el resultado actualizado.", "ok", title="Clip actualizado."),
                R.render_editor_info(job, clip),
                gr.update(choices=_editor_choices(clips), value=clip.id),
                clip.id,
                _editor_sig(job, clips),
                None,
                R.message_html("La vista previa anterior ya no corresponde al clip editado. Pulsa «Vista previa» para regenerarla.", "info"),
            )

        save_clip_btn.click(
            fn=on_save_clip, inputs=clip_edit_inputs,
            outputs=[edit_msg, editor_info_html, clip_dd, current_clip, editor_sig_state, preview_video, preview_msg],
            show_progress="hidden",
        )

        def on_preview(*args):
            clip, error = _save_from_inputs(*args)
            if error or clip is None:
                return (R.message_html(error or "No se pudo guardar el clip.", "err", title="No se pudo preparar la vista previa."),
                        gr.skip(), gr.skip(), gr.skip(), gr.skip(), None, gr.skip())
            job = db.get_job(clip.job_id)
            try:
                result = render_preview(db, clip.job_id, clip.id)
            except AutoClipperError as exc:
                fresh_clip = db.get_clip(clip.id) or clip
                clips = db.get_clips(clip.job_id)
                return (
                    R.message_html(str(exc), "err", title="No se pudo renderizar la vista previa."),
                    R.render_editor_info(job, fresh_clip),
                    gr.update(choices=_editor_choices(clips), value=fresh_clip.id),
                    fresh_clip.id, _editor_sig(job, clips), None,
                    R.message_html("La vista previa falló. Revisa el mensaje y el registro logs/app.log.", "err"),
                )
            except Exception as exc:
                logger.exception("Error inesperado en vista previa")
                fresh_clip = db.get_clip(clip.id) or clip
                clips = db.get_clips(clip.job_id)
                return (
                    R.message_html(f"Error inesperado: {exc}", "err", title="No se pudo renderizar la vista previa."),
                    R.render_editor_info(job, fresh_clip),
                    gr.update(choices=_editor_choices(clips), value=fresh_clip.id),
                    fresh_clip.id, _editor_sig(job, clips), None,
                    R.message_html("La vista previa falló por un error interno. Revisa logs/app.log.", "err"),
                )
            fresh_clip = db.get_clip(clip.id) or clip
            clips = db.get_clips(clip.job_id)
            detail = (
                f"Vista previa 540×960 renderizada en {result.elapsed_seconds:.1f} s · encuadre: "
                f"{FRAMING_USED_LABELS.get(result.framing_used, result.framing_used)} · codificador {result.encoder} · "
                f"duración {result.actual_duration:.1f} s · {result.cue_count} bloques de subtítulos"
            )
            if result.removed_silence_seconds > 0.05:
                detail += f" · silencios recortados: {result.removed_silence_seconds:.1f} s"
            if result.notes:
                detail += " · " + " ".join(result.notes)
            return (
                R.message_html(detail, "ok", title="Vista previa lista."),
                R.render_editor_info(job, fresh_clip),
                gr.update(choices=_editor_choices(clips), value=fresh_clip.id),
                fresh_clip.id, _editor_sig(job, clips), result.output_path,
                R.message_html(detail, "ok", title="Vista previa lista:"),
            )

        preview_btn.click(
            fn=on_preview, inputs=clip_edit_inputs,
            outputs=[edit_msg, editor_info_html, clip_dd, current_clip, editor_sig_state, preview_video, preview_msg],
        )

        def on_regen(job_id, clip_id):
            if not clip_id:
                gr.Warning("Selecciona un clip primero.")
                return gr.skip(), gr.skip(), gr.skip(), gr.skip()
            try:
                updated = regenerate_metadata_for_clip(db, clip_id)
            except AutoClipperError as exc:
                return R.message_html(str(exc), "err", title="No se pudo regenerar con IA."), gr.skip(), gr.skip(), gr.skip()
            except Exception as exc:
                logger.exception("Error regenerando metadatos")
                return R.message_html(f"Error inesperado: {exc}", "err", title="No se pudo regenerar con IA."), gr.skip(), gr.skip(), gr.skip()
            job = db.get_job(updated.job_id)
            clips = db.get_clips(updated.job_id)
            msg = R.message_html(
                "Título, descripción, gancho y keywords regenerados con Ollama. Revisa que el texto sea fiel al contenido del clip.",
                "ok", title="Metadatos actualizados.",
            )
            return msg, updated.title, R.render_editor_info(job, updated), _editor_sig(job, clips)

        regen_btn.click(fn=on_regen, inputs=[current_job, current_clip],
                        outputs=[edit_msg, edit_title, editor_info_html, editor_sig_state])

        def on_add_manual_clip(job_id, start, end, title):
            skips = tuple(gr.skip() for _ in range(len(EDITOR_FIELD_NAMES) + 1))
            if not job_id:
                return (R.message_html("Abre un proyecto primero.", "warn"), *skips)
            try:
                clip = create_manual_clip(db, job_id, start=float(start or 0.0), end=float(end or 0.0), title=title or "")
            except AutoClipperError as exc:
                return (R.message_html(str(exc), "err", title="No se pudo crear el clip manual."), *skips)
            except Exception as exc:
                logger.exception("Error creando clip manual")
                return (R.message_html(f"Error inesperado: {exc}", "err"), *skips)
            job = db.get_job(job_id)
            clips = db.get_clips(job_id)
            payload = _editor_view(job, clips, preferred=clip.id)
            msg = R.message_html(
                f"Clip manual «{clip.title}» añadido ({clip.start:.1f}–{clip.end:.1f}s). Ya puedes previsualizarlo o exportarlo.",
                "ok", title="Clip manual creado.",
            )
            return (msg, *payload, _editor_sig(job, clips))

        manual_add_btn.click(
            fn=on_add_manual_clip,
            inputs=[current_job, manual_start, manual_end, manual_title],
            outputs=[manual_msg, *editor_field_outputs, editor_sig_state],
            show_progress="hidden",
        )

        def on_load_subtitles(clip_id):
            if not clip_id:
                return gr.skip(), R.message_html("Selecciona un clip primero.", "warn")
            try:
                text = load_clip_subtitles_text(db, clip_id)
                if not text:
                    return "", R.message_html("No hay segmentos transcritos en el rango de este clip.", "info")
                return text, R.message_html("Subtítulos cargados. Edita el texto manteniendo <code>ID | texto</code> y pulsa «Guardar subtítulos».", "info")
            except AutoClipperError as exc:
                return gr.skip(), R.message_html(str(exc), "err")

        sub_load_btn.click(fn=on_load_subtitles, inputs=[current_clip], outputs=[sub_editor_box, sub_msg], show_progress="hidden")

        def on_save_subtitles(clip_id, raw_text):
            if not clip_id:
                return R.message_html("Selecciona un clip primero.", "warn"), gr.skip()
            try:
                updated = save_clip_subtitle_overrides(db, clip_id, raw_text or "")
            except AutoClipperError as exc:
                return R.message_html(str(exc), "err", title="No se pudo guardar."), gr.skip()
            count = len(updated.subtitle_overrides or {})
            return (
                R.message_html(f"Se guardaron {count} segmento(s) editado(s). Pulsa «Vista previa» para ver los cambios.", "ok", title="Subtítulos actualizados."),
                None,
            )

        sub_save_btn.click(fn=on_save_subtitles, inputs=[current_clip, sub_editor_box], outputs=[sub_msg, preview_video], show_progress="hidden")

        def on_reset_subtitles(clip_id):
            if not clip_id:
                return gr.skip(), R.message_html("Selecciona un clip primero.", "warn"), gr.skip()
            try:
                _updated, text = reset_clip_subtitle_overrides(db, clip_id)
                return text, R.message_html("Subtítulos restaurados a la transcripción original.", "ok"), None
            except AutoClipperError as exc:
                return gr.skip(), R.message_html(str(exc), "err"), gr.skip()

        sub_reset_btn.click(fn=on_reset_subtitles, inputs=[current_clip], outputs=[sub_editor_box, sub_msg, preview_video], show_progress="hidden")

        def on_translate_subtitles(clip_id, target_lang):
            if not clip_id:
                return gr.skip(), R.message_html("Selecciona un clip primero.", "warn"), gr.skip()
            try:
                updated, text = translate_clip_subtitles_with_ollama(db, clip_id, target_lang or "es")
                label = LANGUAGES.get(target_lang or "es", target_lang)
                return text, R.message_html(f"Subtítulos traducidos a {label} ({len(updated.subtitle_overrides or {})} segmento(s)). Revisa el texto y pulsa «Vista previa».", "ok", title="Traducción lista."), None
            except AutoClipperError as exc:
                return gr.skip(), R.message_html(str(exc), "err", title="No se pudo traducir."), gr.skip()
            except Exception as exc:
                logger.exception("Error traduciendo subtítulos")
                return gr.skip(), R.message_html(f"Error inesperado: {exc}", "err"), gr.skip()

        sub_translate_btn.click(fn=on_translate_subtitles, inputs=[current_clip, sub_lang_dd], outputs=[sub_editor_box, sub_msg, preview_video])

        # ---- exportaciones
        def on_export(job_id, selected_ids, seen):
            skip = tuple(gr.skip() for _ in range(len(TICK_NAMES) + 1))
            if not job_id:
                gr.Warning("Abre un proyecto primero.")
                return skip
            job = db.get_job(job_id)
            if not job:
                gr.Warning("El proyecto ya no existe.")
                return skip
            if job.status in PROCESSING:
                gr.Warning("El proyecto tiene una tarea en curso (análisis o exportación). Espera a que termine o cancélala.")
                return skip
            if not selected_ids:
                gr.Warning("Marca al menos un clip en la lista antes de exportar.")
                return skip
            clips = db.get_clips(job.id)
            if not clips:
                gr.Warning("Este proyecto no tiene clips para exportar. Ejecuta primero el análisis.")
                return skip
            wanted = [c.id for c in clips if c.id in set(selected_ids)]
            if not wanted:
                gr.Warning("Los clips seleccionados ya no existen en este proyecto.")
                return skip
            db.set_clip_selection(job.id, wanted)
            db.update_job(
                job.id, status="export_queued", progress=0.0, phase="Exportación en cola",
                message=f"En cola para exportar {len(wanted)} clip(s)…", error=None, cancel_requested=False, completed_at=None,
            )
            queue.enqueue_export(job.id, wanted)
            gr.Info(f"Exportación encolada: {len(wanted)} clip(s) en 1080×1920. El progreso aparecerá aquí.")
            return _compute_tick(db, hw_box, job.id, {})

        export_btn.click(fn=on_export, inputs=[current_job, export_select, seen_state], outputs=tick_outputs, show_progress="hidden")

        def on_export_clip_selected(clip_id):
            clip = db.get_clip(clip_id) if clip_id else None
            if not clip:
                return gr.update(value=[]), R.render_export_detail(None, None)
            job = db.get_job(clip.job_id)
            return gr.update(value=R.export_file_list(clip)), R.render_export_detail(job, clip)

        exp_clip_dd.change(fn=on_export_clip_selected, inputs=[exp_clip_dd], outputs=[exp_files, exp_detail_html], show_progress="hidden")

        def on_open_folder(job_id, clip_id):
            target: Path | None = None
            if clip_id:
                clip = db.get_clip(clip_id)
                if clip and clip.output_path:
                    target = Path(clip.output_path).parent
            if target is None and job_id:
                job = db.get_job(job_id)
                if job:
                    if job.export_dir and Path(job.export_dir).is_dir():
                        target = Path(job.export_dir)
                    else:
                        target = db.get_settings().resolved_export_dir() / job.id
                        if not target.is_dir():
                            target = db.get_settings().resolved_export_dir()
            if target is None:
                target = db.get_settings().resolved_export_dir()
            ok, message = open_in_file_manager(target)
            if ok:
                gr.Info(message)
            else:
                gr.Warning(message)

        open_folder_btn.click(fn=on_open_folder, inputs=[current_job, exp_clip_dd], outputs=None, show_progress="hidden")

        def on_build_zip(job_id):
            if not job_id:
                gr.Warning("Abre un proyecto primero.")
                return gr.update(value=None, visible=False)
            try:
                zip_path = build_export_zip(db, job_id)
            except AutoClipperError as exc:
                gr.Warning(str(exc))
                return gr.update(value=None, visible=False)
            except Exception as exc:
                logger.exception("Error generando ZIP")
                gr.Warning(f"Error generando ZIP: {exc}")
                return gr.update(value=None, visible=False)
            gr.Info(f"Paquete ZIP creado: {zip_path.name}")
            return gr.update(value=str(zip_path), visible=True)

        zip_btn.click(fn=on_build_zip, inputs=[current_job], outputs=[zip_file])

        def on_delete_export(job_id, clip_id, seen):
            skip = tuple(gr.skip() for _ in range(len(TICK_NAMES) + 1))
            if not job_id or not clip_id:
                gr.Warning("Selecciona un clip exportado para eliminar su exportación.")
                return skip
            try:
                clip = delete_export(db, clip_id)
            except AutoClipperError as exc:
                gr.Warning(str(exc))
                return skip
            except Exception as exc:
                logger.exception("Error eliminando exportación")
                gr.Warning(f"Error inesperado: {exc}")
                return skip
            gr.Info(f"Exportación eliminada: {clip.title}. El clip vuelve a estar disponible para editar y exportar.")
            return _compute_tick(db, hw_box, job_id, {})

        delete_export_btn.click(
            fn=on_delete_export, inputs=[current_job, exp_clip_dd, seen_state], outputs=tick_outputs, show_progress="hidden"
        )

        # ---- configuración
        def on_refresh_hw():
            current = db.get_settings()
            fresh = detect_hardware(current)
            hw_box[0] = fresh
            return R.render_hardware_diagnostics(fresh, current), R.render_hardware_chip(fresh, current), gr.update(choices=fresh.ollama_models)

        refresh_hw_btn.click(fn=on_refresh_hw, inputs=None, outputs=[settings_hw_html, hardware_chip, set_ollama_model])

        def on_test_ollama(url, model):
            connected, models, message = query_ollama_models((url or "").strip() or "http://127.0.0.1:11434")
            if not connected:
                return R.message_html(
                    f"{message}. Inicia Ollama con `ollama serve` y comprueba la URL.", "err", title="Sin conexión con Ollama."
                )
            if not models:
                return R.message_html(
                    "Ollama responde, pero no hay modelos instalados. Descarga uno con, por ejemplo, `ollama pull qwen2.5:7b`.",
                    "warn", title="Sin modelos instalados.",
                )
            listed = ", ".join(models)
            if model and model not in models:
                return R.message_html(
                    f"Conexión correcta, pero el modelo «{model}» no está instalado. Modelos disponibles: {listed}.",
                    "warn", title="Modelo no encontrado.",
                )
            return R.message_html(f"Ollama responde correctamente. Modelos instalados: {listed}.", "ok", title="Conexión correcta.")

        test_ollama_btn.click(fn=on_test_ollama, inputs=[set_ollama_url, set_ollama_model], outputs=[settings_msg], show_progress="hidden")

        settings_inputs = [
            set_ollama_url, set_ollama_model, set_ollama_timeout, set_ollama_temp, set_ollama_ctx,
            set_device, set_whisper_model, set_compute_type, set_export_quality, set_export_encoder,
            set_export_dir, set_default_preset, set_face_fps, set_silence_min, set_scene_detection,
            set_heuristic_fallback, set_max_upload, set_metadata_lang, set_progress_bar, set_title_fade,
            set_title_color, set_title_position, set_watermark_path, set_bg_music_path, set_bg_music_vol,
        ]

        def on_save_settings(
            ollama_url, ollama_model, timeout, temperature, num_ctx, device, whisper_model, compute_type,
            export_quality, export_encoder, export_dir, default_preset, face_fps, silence_min,
            scene_detection, heuristic_fallback, max_upload, metadata_language="es", progress_bar=True,
            title_fade=True, title_color="blanco", title_position="auto", watermark_path="",
            bg_music_path="", bg_music_volume=0.14,
        ):
            skip_count = 10
            try:
                clean_wm = (watermark_path or "").strip()
                if clean_wm and not Path(clean_wm).expanduser().is_file():
                    raise AutoClipperError(f"No se encontró el archivo de marca de agua: {clean_wm}")
                clean_bgm = (bg_music_path or "").strip()
                if clean_bgm and not Path(clean_bgm).expanduser().is_file():
                    raise AutoClipperError(f"No se encontró el archivo de música de fondo: {clean_bgm}")
                new_settings = AppSettings(
                    ollama_url=(ollama_url or "").strip(), ollama_model=(ollama_model or "").strip(),
                    ollama_timeout=int(timeout), ollama_temperature=float(temperature), ollama_num_ctx=int(num_ctx),
                    metadata_language=metadata_language or "es",
                    device=device, whisper_model=whisper_model, whisper_compute_type=compute_type,
                    export_quality=export_quality, export_encoder=export_encoder, export_dir=(export_dir or "").strip(),
                    default_preset=default_preset, face_sample_fps=float(face_fps), silence_min_duration=float(silence_min),
                    progress_bar=bool(progress_bar), title_fade=bool(title_fade), title_color=title_color or "blanco",
                    title_position=title_position or "auto", watermark_path=clean_wm,
                    bg_music_path=clean_bgm, bg_music_volume=float(bg_music_volume),
                    scene_detection=bool(scene_detection), allow_heuristic_fallback=bool(heuristic_fallback),
                    max_upload_mb=int(max_upload),
                )
                if not new_settings.ollama_url.startswith(("http://", "https://")):
                    raise AutoClipperError("La URL de Ollama debe empezar por http:// o https://.")
                if not new_settings.ollama_model:
                    raise AutoClipperError("Debes indicar un modelo de Ollama.")
                try:
                    Path(new_settings.export_dir).mkdir(parents=True, exist_ok=True)
                    probe = Path(new_settings.export_dir) / f".ac_write_test_{int(time.time())}"
                    probe.write_text("ok", encoding="utf-8")
                    probe.unlink(missing_ok=True)
                except OSError as exc:
                    raise AutoClipperError(f"La carpeta de exportación no se puede crear o escribir: {exc}") from exc
                db.save_settings(new_settings)
            except ValidationError as exc:
                return (R.message_html(_pydantic_error(exc), "err", title="Configuración inválida."), *[gr.skip()] * skip_count)
            except AutoClipperError as exc:
                return (R.message_html(str(exc), "err", title="No se pudo guardar."), *[gr.skip()] * skip_count)
            except Exception as exc:
                logger.exception("Error guardando configuración")
                return (R.message_html(f"Error inesperado: {exc}", "err", title="No se pudo guardar."), *[gr.skip()] * skip_count)

            fresh = detect_hardware(new_settings)
            hw_box[0] = fresh
            msg = R.message_html(
                "Configuración guardada. La conexión, el dispositivo, la calidad y el codificador se aplican a los próximos "
                "análisis y exportaciones; el preset y el modelo de Whisper son los valores por defecto de nuevos proyectos. "
                "La carpeta de exportación se usa en las siguientes exportaciones.",
                "ok", title="Configuración guardada.",
            )
            return (
                msg,
                R.render_hardware_chip(fresh, new_settings),
                R.render_hardware_diagnostics(fresh, new_settings),
                R.render_create_info(new_settings),
                gr.update(choices=R.whisper_choices(), value=new_settings.whisper_model),
                gr.update(value=new_settings.device),
                gr.update(choices=R.quality_choices(), value=new_settings.export_quality),
                gr.update(choices=fresh.ollama_models, value=new_settings.ollama_model),
                gr.update(choices=R.preset_choices(), value=new_settings.default_preset),
                R.render_preset_preview(new_settings.default_preset),
            )

        save_settings_btn.click(
            fn=on_save_settings, inputs=settings_inputs,
            outputs=[
                settings_msg, hardware_chip, settings_hw_html, create_info_html, whisper_dd, device_radio,
                quality_dd, ollama_model_dd, preset_dd, preset_preview_html,
            ],
        )

        def on_refresh_storage():
            return R.render_storage_usage(storage_usage_summary()), ""

        refresh_storage_btn.click(fn=on_refresh_storage, inputs=None, outputs=[storage_html, storage_msg], show_progress="hidden")

        def on_cleanup_storage():
            from core.utils import format_bytes

            freed, skipped = cleanup_storage(db)
            note = f"Se liberaron {format_bytes(freed)} de caché, temporales y vistas previas."
            if skipped:
                note += f" Se omitieron {len(skipped)} elemento(s) en uso."
            return R.render_storage_usage(storage_usage_summary()), R.message_html(note, "ok", title="Limpieza completada.")

        cleanup_storage_btn.click(fn=on_cleanup_storage, inputs=None, outputs=[storage_html, storage_msg], show_progress="hidden")

        demo._ac_context = {"db": db, "queue": queue, "hw_box": hw_box}  # type: ignore[attr-defined]
    return demo


def launch_kwargs(db: Database) -> dict[str, Any]:
    settings = db.get_settings()
    allowed = [str(Path(__file__).resolve().parent.parent / "storage")]
    try:
        allowed.append(str(settings.resolved_export_dir()))
    except Exception:
        pass
    return {
        "theme": build_theme(),
        "css": CSS,
        "js": FORCE_DARK_JS,
        "allowed_paths": allowed,
        "footer_links": [],
        "show_error": True,
    }
