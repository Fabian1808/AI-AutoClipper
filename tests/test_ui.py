"""Pruebas de la interfaz: renderizadores HTML, construcción de Gradio, lógica del tick y humo HTTP real.

Las pruebas de renderizadores y del tick no necesitan navegador. La última prueba
arranca Gradio de verdad en un puerto libre, habla con él por HTTP y usa
`gradio_client` para recorrer el flujo abrir proyecto → editor → guardar →
exportar → eliminar exportación.
"""
from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path

import gradio as gr
import pytest

from config import PRESETS, QUALITY_PROFILES, SUBTITLE_TEMPLATES, WHISPER_MODELS, AppSettings, get_preset
from core.system_info import HardwareInfo
from core.video_loader import VideoInfo
from database.models import Clip, Job
from services import export_service
from services.job_queue import JobQueue
from ui import app as ui_app
from ui import renderers as R
from ui.app import (
    EDITOR_FIELD_NAMES,
    TICK_NAMES,
    _compute_tick,
    _editor_choices,
    _editor_sig,
    _editor_view,
    _job_choices,
    build_ui,
    launch_kwargs,
)

from conftest import FFMPEG, FFPROBE, make_transcript, make_video, requires_ffmpeg

SKIP = {"__type__": "update"}

SCORES = {"interes": 8.5, "claridad": 7.8, "coherencia": 8.1, "contexto": 7.5, "retencion": 8.8, "inicio": 7.0, "cierre": 8.2}


def make_hw(**overrides) -> HardwareInfo:
    data = dict(
        os_name="Linux de prueba", kernel="6.14", cpu_name="CPU de prueba", cpu_cores_logical=32, cpu_cores_physical=24,
        ram_total_gb=32.0, ram_available_gb=24.0, disk_free_gb=200.0, gpu_name="NVIDIA GeForce RTX 4060",
        gpu_count=1, vram_total_mb=8192, vram_free_mb=7000, driver_version="620.73", cuda_available=True,
        cuda_device_count=1, ctranslate2_version="4.9.5", ffmpeg_version="8.0.1", ffmpeg_nvenc=True,
        ollama_connected=True, ollama_models=["qwen2.5-coder:7b-32k", "llama3:8b"], ollama_endpoint="http://127.0.0.1:11434",
    )
    data.update(overrides)
    return HardwareInfo(**data)


def make_job(job_id: str = "jobui00001", **overrides) -> Job:
    data = dict(
        id=job_id, video_hash=f"hash-{job_id}", signature=f"sig-{job_id}", filename="mi_video.mp4",
        stored_path="/tmp/no-existe.mp4", duration_seconds=86.13, width=1280, height=720, fps=30.0, size_bytes=5_000_000,
        has_audio=True, video_codec="h264", audio_codec="aac", preset="educativo", min_duration=30.0, max_duration=60.0,
        clip_count=3, whisper_model="small", ollama_model="qwen2.5-coder:7b-32k", language="es", output_quality="equilibrada",
        device="auto", status="awaiting_review", progress=100.0, phase="Listo para revisar",
        message="Análisis completado con Ollama.", analysis_engine="ollama:qwen2.5-coder:7b-32k", detected_language="es",
        timings={"scene_detection": 0.0, "transcription": 1.7, "ai_analysis": 16.6, "total": 18.3},
    )
    data.update(overrides)
    return Job(**data)


def make_clip(clip_id: str, job_id: str, **overrides) -> Clip:
    data = dict(
        id=clip_id, job_id=job_id, idx=0, start=5.0, end=40.0, duration=35.0, title="Momento clave",
        description="Descripción sugerida del clip", hook="Gancho inicial", summary="Resumen del clip", category="explicacion",
        keywords=["clave", "método"], scores=SCORES, composite_score=8.4, selected=True, template="educativo",
        framing_mode="blur", zoom=False, remove_silences=True, words_per_caption=5, status="candidate",
    )
    data.update(overrides)
    return Clip(**data)


def tick_map(values: tuple) -> dict[str, object]:
    """Convierte la salida posicional de `_compute_tick` en un diccionario nombre → valor."""
    assert len(values) == len(TICK_NAMES) + 1
    return {**dict(zip(TICK_NAMES, values[:-1])), "seen": values[-1]}


def updated(value: object) -> bool:
    return value != SKIP


def plain(html_text: str) -> str:
    import html as html_lib
    import re

    return " ".join(re.sub(r"<[^>]+>", " ", html_lib.unescape(html_text)).split())


# =============================================================== renderizadores
def test_escape_and_badges_escape_untrusted_text():
    raw = R.e('<script>alert("x")</script> & <b>')
    assert "<script>" not in raw and "&lt;script&gt;" in raw and "&amp;" in raw
    assert R.e(None) == ""
    assert "<b>" not in R.badge("<i>texto</i>", "green")
    assert "&lt;i&gt;texto&lt;/i&gt;" in R.badge("<i>texto</i>", "green")
    assert "Listo para revisar" in R.status_badge("awaiting_review")
    assert "Exportado" in R.clip_status_badge("exported")
    assert "estado-desconocido" in R.status_badge("estado-desconocido")  # no rompe con estados nuevos
    assert "Título" in R.banner("detalle", "warn", title="Título")
    assert R.message_html("") == ""
    failure = R.message_html("algo falló", "err")
    assert "ac-banner err" in failure and "algo falló" in failure
    empty = R.empty_state("🎬", "Sin nada", "Texto de ayuda")
    assert "Sin nada" in empty and "Texto de ayuda" in empty


def test_progress_card_clamps_percent():
    card = R.progress_card("Analizando", "Mensaje <b>", 140.5, active=True)
    assert "100%" in card and "width:100.0%" in card and "ac-progress-fill active" not in card
    assert "Mensaje &lt;b&gt;" in card
    negative = R.progress_card("", "", -5)
    assert "0%" in negative and "width:0.0%" in negative and "Procesando…" in negative
    half = R.progress_card("Fase", "Mitad", 50, active=False)
    assert "50%" in half and "width:50.0%" in half and "ac-progress-fill active" not in half


def test_render_brand_and_hardware_chip_and_diagnostics():
    hw = make_hw()
    settings = AppSettings()
    brand = R.render_brand()
    assert "AutoClipper" in brand and "1080×1920" in brand
    chip = R.render_hardware_chip(hw, settings)
    assert "NVIDIA GeForce RTX 4060 · 8 GB VRAM" in chip
    assert "CUDA disponible" in chip
    assert "Whisper: Automático · modelo small" in chip
    assert "CPU 32 hilos" in chip and "RAM libre 24.0 GB" in chip
    assert "FFmpeg 8.0.1 · NVENC" in chip
    assert "Ollama conectado · 2 modelos" in chip
    assert "Disco libre 200 GB" in chip

    offline = R.render_hardware_chip(
        make_hw(gpu_name=None, cuda_available=False, ffmpeg_nvenc=False, ollama_connected=False, ollama_models=[],
                ffmpeg_version="", disk_free_gb=12.4),
        AppSettings(device="cpu", whisper_model="tiny"),
    )
    assert "Sin GPU NVIDIA" in offline and "CUDA no disponible" in offline
    assert "Ollama sin conexión" in offline and "Whisper: CPU · modelo tiny" in offline
    assert 'ac-chip bad"><span class="ac-dot"></span>FFmpeg ?' in offline
    assert "Disco libre 12 GB" in offline

    diag = R.render_hardware_diagnostics(make_hw(errors=["Ollama no responde", "<script>x</script>"]), settings)
    for fragment in ("Linux de prueba", "CPU de prueba (24 núcleos / 32 hilos)", "32.0 GB totales", "8192 MB totales",
                     "CTranslate2 4.9.5", "NVENC sí", "qwen2.5-coder:7b-32k, llama3:8b", "Ollama no responde"):
        assert fragment in plain(diag)
    assert "<script>" not in diag and "&lt;script&gt;" in diag


def test_render_dashboard_empty_and_with_jobs():
    hw = make_hw()
    settings = AppSettings()
    stats = {"total_jobs": 0, "processed": 0, "pending": 0, "exported_clips": 0, "candidates": 0, "failed": 0}
    empty = R.render_dashboard(stats, [], hw, settings)
    assert "Todavía no hay proyectos" in empty
    assert "Nuevo proyecto" in empty
    assert "Vertical 1080×1920 (9:16)" in empty and "H.264 + AAC" in plain(empty)
    assert settings.export_dir in empty  # ruta de exportación mostrada con escape

    jobs = [
        make_job("jobrun00001", filename="<b>directo</b>.mp4", status="analyzing", progress=45.0, phase="Selección con IA",
                 preset="viral"),
        make_job("jobdone0001", filename="listo.mp4", status="awaiting_review"),
        make_job("jobfail0001", filename="roto.mp4", status="failed", progress=12.0, error="Ollama no responde <timeout> " * 4),
    ]
    stats = {"total_jobs": 3, "processed": 1, "pending": 2, "exported_clips": 4, "candidates": 9, "failed": 1}
    html_out = R.render_dashboard(stats, jobs, hw, settings)
    text = plain(html_out)
    assert "Proyectos recientes" in text and "3" in text
    assert "1 completados · 9 clips candidatos" in text
    assert "4" in text and "Clips exportados" in text
    assert "&lt;b&gt;directo&lt;/b&gt;.mp4" in html_out and "<b>directo</b>" not in html_out
    assert "· 45%" in text and "Selección con IA" in text
    assert "Viral / Entretenimiento" in text or get_preset("viral").label in text
    assert "Ollama no responde" in text and "<timeout>" not in html_out
    # Solo se muestran los 8 más recientes como máximo; con 3 no hay problema.
    assert text.count("· 45%") == 1


def test_render_preset_preview_shows_real_preset_parameters():
    for key, preset in PRESETS.items():
        rendered = R.render_preset_preview(key)
        text = plain(rendered)
        assert preset.description[:40] in text
        assert f"Duración ideal: {preset.ideal_min}–{preset.ideal_max} s" in text
        assert "Zoom: sí" in text if preset.zoom else "Zoom: no" in text
        assert "Silencios: se recortan" in text if preset.remove_silences else "Silencios: se conservan" in text
        assert f"Subtítulos: {preset.words_per_caption} palabras" in text
        assert "Pesos de selección:" in text
        assert SUBTITLE_TEMPLATES[preset.template].label in text
        assert preset.prompt_focus[:30] in text
    # Un preset desconocido cae al preset general (get_preset lo sustituye).
    assert R.render_preset_preview("clave-inexistente") == R.render_preset_preview("general")


def test_render_video_info_reports_metadata_and_warnings():
    info = VideoInfo(path="/tmp/v.mp4", filename="charla.mp4", duration_seconds=86.13, width=1280, height=720, fps=30.0,
                     video_codec="h264", audio_codec="aac", has_audio=True, size_bytes=5 * 1024 * 1024, orientation="horizontal")
    rendered = R.render_video_info(info)
    text = plain(rendered)
    assert "charla.mp4" in text and "01:26" in text and "1280×720 · Horizontal (16:9)" in text
    assert "30.00" in text and "H264" in text and "AAC" in text and "5.0 MB" in text
    assert "no se podrá transcribir" not in text and "menos de 15 segundos" not in text

    silent = info.model_copy(update={"filename": "mudo <x>.mov", "has_audio": False, "audio_codec": None, "duration_seconds": 9.5})
    rendered_silent = R.render_video_info(silent)
    assert "&lt;x&gt;" in rendered_silent and "<x>" not in rendered_silent
    assert "SIN AUDIO" in rendered_silent and "Sin audio." in plain(rendered_silent)
    assert "menos de 15 segundos" in plain(rendered_silent)


def test_render_create_info_mentions_current_settings():
    info = R.render_create_info(AppSettings(whisper_model="tiny", device="cpu"))
    assert "tiny · ~75 MB · muy rápido" in plain(info)
    assert "dispositivo cpu" in plain(info)
    assert "storage/models/whisper" in plain(info)


def test_render_analysis_empty_queued_failed_cancelled_and_candidates(tmp_path):
    hw = make_hw()
    assert "Ningún proyecto abierto" in R.render_analysis(None, [])

    queued = R.render_analysis(make_job(status="analyzing", progress=42.0, phase="Transcribiendo", message="Van 10 de 20 segmentos"), [])
    text = plain(queued)
    assert "Analizando" in text and "42%" in text and "Transcribiendo" in text and "Van 10 de 20 segmentos" in text
    assert "ac-step done" in queued and "ac-step active" in queued

    failed = R.render_analysis(make_job(status="failed", error="Ollama devolvió JSON inválido"), [])
    text = plain(failed)
    assert "El análisis no se completó." in text and "Ollama devolvió JSON inválido" in text
    assert "ollama list" in text and "logs/app.log" in text

    cancelled = R.render_analysis(make_job(status="cancelled", phase="Cancelado"), [])
    assert "Trabajo cancelado." in plain(cancelled)

    # Análisis real en disco con diagnóstico para comprobar que se lee y se muestra.
    analysis_path = tmp_path / "analysis.json"
    analysis_path.write_text(json.dumps({
        "diagnostics": {"received": 2, "rejected": [{"reason": "fuera de rango"}], "deduplicated": 1},
        "transcription_cached": True,
    }), encoding="utf-8")
    job = make_job(analysis_path=str(analysis_path), status="awaiting_review",
                   message="Análisis completado: 2 clips propuestos con Ollama.")
    clips = [
        make_clip("clipui00001", job.id, title="Título <script>alert(1)</script>", description="Descripción visible", idx=0,
                  summary=""),
        make_clip("clipui00002", job.id, idx=1, title="Segundo momento", status="exported", output_path=str(tmp_path / "clip.mp4"),
                  export_error=None, selected=False, category="consejo", summary="Resumen del segundo"),
        make_clip("clipui00003", job.id, idx=2, title="Fracasó al exportar", export_error="FFmpeg falló", framing_mode="auto",
                  zoom=True, remove_silences=False, status="failed"),
    ]
    rendered = R.render_analysis(job, clips)
    text = plain(rendered)
    assert "Listo para revisar" in text and "demo_speech" not in text and "mi_video.mp4" in text
    assert "IA local · Ollama (qwen2.5-coder:7b-32k)" in text
    assert "Idioma detectado: es" in text and "Preset: Educativo" in text
    assert "3 clip(s) candidato(s)" in text
    assert "Duración pedida" in text and "30–60 s · hasta 3 clips" in text
    assert "2 propuestas de la IA" in text and "1 descartadas" in text and "1 duplicadas" in text
    assert "Transcripción reutilizada desde la caché del video" in text
    assert "Escenas 0.0s" in text or "Transcripción 1.7s" in text
    assert "<script>alert(1)</script>" not in rendered and "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "Descripción visible" in text  # sin resumen, la tarjeta muestra la descripción
    assert "Resumen del segundo" in text
    assert "8.5" in text and "Interés" in text and "Cierre" in text
    assert "Encuadre Fondo desenfocado" in text and "Zoom suave" in text and "Conserva silencios" in text
    assert "Exportado: clip.mp4" in text and "Error de exportación: FFmpeg falló" in text
    assert "ac-badge green" in rendered and "ac-badge purple" in rendered

    # Resultado heurístico: debe etiquetarse explícitamente como SIN IA.
    heuristic = R.render_analysis(make_job(analysis_engine="heuristic_fallback", message="Generado por heurística local sin IA."), [])
    text = plain(heuristic)
    assert "Selección heurística de emergencia (sin IA)" in text
    assert "Resultado sin IA:" in text and "sin IA" in text

    completed = R.render_analysis(make_job(status="completed", analysis_engine="ollama:x"), [])
    assert "Proyecto exportado." in plain(completed)
    exporting = R.render_analysis(make_job(status="exporting", analysis_engine="ollama:x"), [])
    assert "La exportación está en curso" in plain(exporting)
    no_clips = R.render_analysis(make_job(), [])
    assert "Sin candidatos guardados" in plain(no_clips)


def test_render_analysis_ignores_broken_analysis_file(tmp_path):
    bad = tmp_path / "analysis.json"
    bad.write_text("{json roto", encoding="utf-8")
    rendered = R.render_analysis(make_job(analysis_path=str(bad)), [])
    assert "Diagnóstico" not in plain(rendered)
    assert "Listo para revisar" in plain(rendered)


def test_render_transcript_pending_and_real_rows():
    assert "Transcripción pendiente" in R.render_transcript(None)
    assert "Transcripción pendiente" in R.render_transcript({"segments": []})
    transcript = make_transcript(duration=12.0)
    transcript["segments"][0]["text"] = "Texto con <b>etiquetas</b> & símbolos"
    transcript["segments"].append({"start": 11.0, "end": 11.5, "text": "   ", "words": []})  # se omite
    transcript["model"] = "tiny"
    transcript["compute_type"] = "int8"
    rendered = R.render_transcript(transcript)
    text = plain(rendered)
    assert "Idioma: es (99%)" in text and "Modelo: tiny" in text
    assert "Dispositivo: CPU · int8" in text
    assert "5 segmentos · 24 palabras" in text  # 4 segmentos reales + 1 vacío en la lista original
    assert "&lt;b&gt;etiquetas&lt;/b&gt; &amp; símbolos" in rendered
    assert "00:00 → 00:03" in text  # primera fila con marcas de tiempo (0.2 s → 3.02 s redondeado)
    assert "Desde caché" not in text
    assert "Desde caché" in plain(R.render_transcript({**transcript, "cached": True}))
    assert rendered.count('class="ac-seg"') == 4  # el segmento vacío se omite
    assert "00:11" not in text


def test_render_editor_info_states(tmp_path):
    hw = make_hw()
    assert "Ningún proyecto abierto" in R.render_editor_info(None, None)
    assert "El análisis sigue en curso" in plain(R.render_editor_info(make_job(status="analyzing", progress=30.0), None))
    assert "Este proyecto no tiene clips" in plain(R.render_editor_info(make_job(), None))

    job = make_job(filename="charla.mp4", width=1280, height=720)
    clip = make_clip("clipui00010", job.id, title="Título <clip>", template="impacto", framing_mode="rostro", zoom=True,
                     remove_silences=False, words_per_caption=4)
    rendered = R.render_editor_info(job, clip)
    text = plain(rendered)
    assert "Clip 1" in text and "charla.mp4 · 01:26 · 1280×720" in text
    assert "00:05 → 00:40 (00:35)" in text
    assert "8.4/10 · categoría explicacion" in text
    assert "Impacto" in text and "Seguimiento de rostro" in text and "Zoom sí · eliminar silencios no · 4 palabras/subtítulo" in text
    assert "Descripción sugerida" in text and "Descripción sugerida del clip" in text
    assert "&lt;clip&gt;" in rendered and "<clip>" not in rendered
    assert "ya está exportado" not in text

    exported_files = tmp_path / "exportado.mp4"
    exported_files.write_bytes(b"x")
    exported = clip.model_copy(update={"status": "exported", "output_path": str(exported_files)})
    text = plain(R.render_editor_info(job, exported))
    assert "Exportado exportado.mp4" in text and "ya está exportado" in text and "elimina primero su exportación" in text

    failed = clip.model_copy(update={"status": "failed", "export_error": "FFmpeg abortó", "description": "", "summary": "Resumen alternativo"})
    text = plain(R.render_editor_info(job, failed))
    assert "El último intento de exportación falló: FFmpeg abortó" in text
    assert "Resumen alternativo" in text and "Descripción sugerida" not in text


def test_render_export_status_all_states(tmp_path):
    assert "Ningún proyecto abierto" in R.render_export_status(None)
    assert "El análisis aún está en curso" in plain(R.render_export_status(make_job(status="analyzing")))
    queued = R.render_export_status(make_job(status="export_queued", phase="Exportación en cola", progress=0.0, message="En cola para exportar 2 clip(s)…"))
    assert "0%" in plain(queued) and "En cola para exportar 2 clip(s)…" in plain(queued) and "Exportación en cola" in plain(queued)
    exporting = R.render_export_status(make_job(status="exporting", phase="Renderizando clip 1/2", progress=55.0, message="Clip 1"))
    assert "55%" in plain(exporting) and "Renderizando clip 1/2" in plain(exporting)
    failed = R.render_export_status(make_job(status="failed", error="Disco lleno"))
    assert "La exportación no se completó." in plain(failed) and "Disco lleno" in plain(failed)
    cancelled = R.render_export_status(make_job(status="cancelled"))
    assert "La exportación fue cancelada." in plain(cancelled)

    completed = make_job(status="completed", phase="Exportación completada", message="1/1 clip(s) exportado(s) en /tmp/salida",
                         export_dir=str(tmp_path / "salida"), completed_at="2026-12-25T22:30:00+00:00",
                         timings={"export": 10.4, "total": 28.7})
    text = plain(R.render_export_status(completed))
    assert "Exportación completada:" in text and "1/1 clip(s) exportado(s)" in text
    assert str(tmp_path / "salida") in text and "25/12/2026" in text and "Exportación 10.4s" in text
    with_issues = R.render_export_status(completed.model_copy(update={"phase": "Exportación completada con incidencias"}))
    assert "Exportación completada con incidencias:" in plain(with_issues)

    awaiting = R.render_export_status(make_job(status="awaiting_review", analysis_engine="ollama:x"))
    assert "El análisis está listo." in plain(awaiting)


def test_export_gallery_detail_choices_and_file_list(tmp_path):
    job = make_job("jobexp00001")
    candidate = make_clip("clipexp0001", job.id, idx=0)
    assert "Todavía no hay clips exportados" in plain(R.render_export_gallery(job, [candidate]))
    assert R.render_export_gallery(None, []) == ""

    out_dir = tmp_path / "salida"
    out_dir.mkdir()
    mp4 = out_dir / "clip.mp4"
    mp4.write_bytes(b"mp4")
    srt = out_dir / "clip.srt"
    srt.write_text("1\n", encoding="utf-8")
    thumb = tmp_path / "thumb.jpg"
    thumb.write_bytes(b"jpg")
    meta = out_dir / "clip.metadata.json"
    meta.write_text("{}", encoding="utf-8")
    exported = candidate.model_copy(update={
        "status": "exported", "output_path": str(mp4), "srt_path": str(srt), "thumbnail_path": str(thumb),
        "title": "Título <exportado>", "description": "Descripción " * 30,
    })

    gallery = R.render_export_gallery(job, [candidate, exported])
    text = plain(gallery)
    assert "1 clip(s) exportado(s)" in text and "&lt;exportado&gt;" in gallery and "<exportado>" not in gallery
    assert "1080×1920" in text and "MP4 + SRT" in text and "Archivo no encontrado" not in text
    assert R.file_url(thumb) in gallery  # miniatura servida como URL de archivo codificada
    assert f'alt="Miniatura de {R.e(exported.title)}"' in gallery
    assert "clip.mp4" in text and "…" in text  # descripción recortada a 150 caracteres

    missing = exported.model_copy(update={"output_path": str(out_dir / "no-existe.mp4"), "thumbnail_path": None})
    assert "Archivo no encontrado" in plain(R.render_export_gallery(job, [missing]))

    detail = R.render_export_detail(job, exported)
    text = plain(detail)
    assert "Clip 1 exportado" in text and "Gancho:" in text and "Gancho inicial" in text
    assert "Hashtags sugeridos" in text and "#clave #método" in text
    assert "Video MP4" in text and "✓" in text and "no encontrado" not in text
    assert "H.264 + AAC en 1080×1920" in text
    detail_missing = plain(R.render_export_detail(job, missing))
    assert "✗ (no encontrado)" in detail_missing
    assert "Selecciona un clip exportado" in plain(R.render_export_detail(None, None))
    assert "Selecciona un clip exportado" in plain(R.render_export_detail(job, None))

    files = R.export_file_list(exported)
    assert files == [str(mp4.resolve()), str(srt.resolve()), str(thumb.resolve()), str(meta.resolve())]
    assert R.export_file_list(None) == []
    assert R.export_file_list(missing) == [str(srt.resolve())]  # solo se listan archivos que existen de verdad
    no_meta = exported.model_copy(update={"thumbnail_path": None})
    assert R.export_file_list(no_meta) == [str(mp4.resolve()), str(srt.resolve()), str(meta.resolve())]

    choices = R.export_choices([candidate, exported, candidate.model_copy(update={"export_error": "falló", "idx": 2})])
    assert choices[0][1] == candidate.id and choices[0][0].startswith("• Clip 1: ")
    assert choices[1][0].startswith("✓ Clip 1: Título <exportado>") and "· 00:35 · 8.4/10" in choices[1][0]
    assert "1080" not in choices[1][0] and "MP4" not in choices[1][0]
    assert choices[2][0].startswith("⚠ Clip 3: ")
    assert "8.4/10" in choices[0][0] and "00:35" in choices[0][0]

    assert R.render_clip_duration_hint(None) == ""
    hint = plain(R.render_clip_duration_hint(candidate))
    assert "5.00s → 40.00s" in hint and "00:35" in hint


def test_choice_lists_cover_all_configuration_options():
    presets = R.preset_choices()
    assert [key for _label, key in presets] == list(PRESETS)
    assert all(label == PRESETS[key].label for label, key in presets)
    assert dict((key, label) for label, key in R.template_choices()) == {k: v.label for k, v in SUBTITLE_TEMPLATES.items()}
    assert dict((key, label) for label, key in R.quality_choices()) == {k: v.label for k, v in QUALITY_PROFILES.items()}
    assert [key for _label, key in R.whisper_choices()] == list(WHISPER_MODELS)
    assert "small · ~480 MB · recomendado" in dict(R.whisper_choices())
    assert all(len(label) > 0 for label, _key in presets)


# ============================================================ build_ui / helpers
class _FakeHardwarePatch:
    def __init__(self, hw: HardwareInfo):
        self.hw = hw

    def __call__(self, settings=None):
        return self.hw


def test_build_ui_creates_six_tabs_and_expected_events(db, monkeypatch):
    hw = make_hw()
    monkeypatch.setattr(ui_app, "detect_hardware", _FakeHardwarePatch(hw))
    queue = JobQueue(db)
    demo = build_ui(db, queue)
    cfg = demo.get_config_file()
    assert cfg["title"] == "AI AutoClipper · clips verticales con IA local"
    assert cfg["analytics_enabled"] is False
    assert len(cfg["components"]) >= 140
    tabs = [c["props"]["label"] for c in cfg["components"] if c["type"] == "tabitem"]
    assert tabs == ["Dashboard", "Nuevo proyecto", "Análisis", "Editor de clips", "Exportaciones", "Configuración"]
    tabs_container = next(c for c in cfg["components"] if c["type"] == "tabs")
    assert tabs_container["props"]["elem_id"] == "ac-tabs"
    assert tabs_container["props"]["selected"] == "dashboard"
    # Cada pestaña tiene su id para poder seleccionarla desde un handler.
    tab_ids = [c["props"].get("id") for c in cfg["components"] if c["type"] == "tabitem"]
    assert tab_ids == ["dashboard", "new", "analysis", "editor", "exports", "settings"]

    deps = {d.get("api_name"): d for d in cfg["dependencies"]}
    for name in ("on_tick", "on_new_tab", "on_open_project", "on_create_job", "on_cancel", "on_retry", "on_goto_exports",
                 "on_goto_editor", "on_editor_tab_select", "on_reload_clips", "on_clip_selected", "on_save_clip",
                 "on_preview", "on_regen", "on_export", "on_export_clip_selected", "on_open_folder", "on_delete_export",
                 "on_refresh_hw", "on_test_ollama", "on_save_settings"):
        assert name in deps, f"falta el evento {name}"
    assert deps["on_tick"]["api_visibility"] == "private"  # el timer no se expone como API pública
    assert deps["on_tick"]["queue"] is False
    # El timer existe y está activo.
    timer = next(c for c in cfg["components"] if c["type"] == "timer")
    assert timer["props"]["active"] is True and float(timer["props"]["value"]) == pytest.approx(1.2)

    context = demo._ac_context
    assert context["db"] is db and context["queue"] is queue
    assert context["hw_box"][0] is hw
    # Sin trabajos: el dashboard ya viene poblado y no hay proyectos en el desplegable.
    assert any("Todavía no hay proyectos" in str(c.get("props", {}).get("value", "")) for c in cfg["components"])
    kwargs = launch_kwargs(db)
    assert kwargs["theme"] is not None and kwargs["css"] and kwargs["js"]
    assert kwargs["show_error"] is True and kwargs["footer_links"] == []
    allowed = kwargs["allowed_paths"]
    assert any(p.endswith("storage") for p in allowed)
    assert str(db.get_settings().resolved_export_dir()) in allowed


def test_build_ui_starts_with_existing_jobs_and_hardware_models(db, monkeypatch):
    hw = make_hw(ollama_models=["modelo-a", "modelo-b"])
    monkeypatch.setattr(ui_app, "detect_hardware", _FakeHardwarePatch(hw))
    job = db.insert_job(make_job("jobui00002", filename="proyecto_guardado.mp4"))
    cfg = build_ui(db, JobQueue(db)).get_config_file()
    dropdowns = [c for c in cfg["components"] if c["type"] == "dropdown"]
    project_dd = next(c for c in dropdowns if c["props"].get("elem_id") == "ac-project-dd")
    assert [choice[1] for choice in project_dd["props"]["choices"]] == [job.id]
    assert "proyecto_guardado.mp4" in project_dd["props"]["choices"][0][0]
    model_choices = [
        [choice[1] if isinstance(choice, (list, tuple)) else choice for choice in c["props"].get("choices", [])]
        for c in dropdowns
    ]
    assert ["modelo-a", "modelo-b"] in model_choices  # Gradio normaliza las opciones a pares (valor, etiqueta)
    ollama_dd = next(c for c in dropdowns if c["props"].get("label") == "Modelo de Ollama para seleccionar momentos")
    assert ollama_dd["props"]["value"] == "qwen2.5-coder:7b-32k"  # valor actual aunque aún no esté en la lista
    # El dashboard inicial refleja el trabajo existente.
    html_values = [str(c["props"].get("value", "")) for c in cfg["components"] if c["type"] == "html"]
    assert any("proyecto_guardado.mp4" in v and "Proyectos recientes" in v for v in html_values)


def test_job_and_editor_choice_labels_and_sig():
    job = make_job("jobui00003", filename="x" * 60, status="analyzing", preset="profesional", created_at="2026-12-25T10:00:00+00:00")
    choices = _job_choices([job])
    label, value = choices[0]
    assert value == job.id
    assert label.startswith("◉ ") and "…" in label and "Profesional" in label and "25/12" in label and "#jobu" in label
    assert job.filename not in label

    shorter = make_job("jobui00004", filename="corto.mp4", status="failed", preset="viral", created_at="2026-01-02T10:00:00+00:00")
    assert _job_choices([shorter])[0][0] == "✕ corto.mp4 · Viral / Entretenimiento · 02/01 · #jobu"

    clips = [
        make_clip("clipe00001", job.id, idx=0, title="T" * 60),
        make_clip("clipe00002", job.id, idx=1, title="Exportado", status="exported", composite_score=9.1),
        make_clip("clipe00003", job.id, idx=2, title="Con error", export_error="x"),
    ]
    editor_choices = _editor_choices(clips)
    assert [value for _label, value in editor_choices] == ["clipe00001", "clipe00002", "clipe00003"]
    assert editor_choices[0][0].startswith("• Clip 1: ") and "…" in editor_choices[0][0]
    assert editor_choices[1][0].startswith("✓ Clip 2: Exportado") and "9.1/10" in editor_choices[1][0]
    assert editor_choices[2][0].startswith("⚠ Clip 3: ")
    assert _editor_sig(None, []) == "none"
    sig = _editor_sig(job, clips)
    assert sig.startswith(job.id + "|") and "clipe00001" in sig and "exported" in sig
    assert _editor_sig(job, clips) == sig

    view = _editor_view(None, [])
    assert view[0] == {"choices": [], "value": None, "__type__": "update"}
    assert view[1] == "" and view[9].count("Ningún proyecto abierto") == 1 and view[12] is None

    view = _editor_view(job, clips, preferred="no-existe", fallback="clipe00002")
    assert view[0]["value"] == "clipe00002"  # usa el fallback (clip abierto previamente)
    assert view[1] == "Exportado" and view[2] == 5.0 and view[3] == 40.0 and view[4] == "educativo"
    assert view[5] == "blur" and view[6] == 5 and view[7] is False and view[8] is True
    assert view[12] == "clipe00002" and view[10] is None  # sin vista previa en disco
    view = _editor_view(job, clips)
    assert view[0]["value"] == "clipe00001" and view[12] == "clipe00001"


# ==================================================================== _compute_tick
def test_compute_tick_without_job_updates_once_then_skips(db):
    hw_box = [make_hw()]
    first = tick_map(_compute_tick(db, hw_box, None, {}))
    for name in ("jobs_dd", "dashboard_html", "analysis_html", "transcript_html", "cancel_btn", "retry_btn",
                 "export_status_html", "exports_gallery_html", "export_select", "export_btn", "exp_clip_dd",
                 "exp_files", "exp_detail_html"):
        assert updated(first[name]), f"{name} debería actualizarse la primera vez"
    assert first["cancel_btn"]["interactive"] is False
    assert first["retry_btn"]["visible"] is False and first["export_btn"]["interactive"] is False
    assert first["export_select"]["choices"] == [] and first["exp_clip_dd"]["value"] is None
    assert first["exp_files"]["value"] == []
    assert "Ningún proyecto abierto" in first["analysis_html"]
    assert "Todavía no hay proyectos" in first["dashboard_html"]
    assert first["seen"]["job_key"] == "none"

    second = tick_map(_compute_tick(db, hw_box, None, first["seen"]))
    assert all(second[name] == SKIP for name in TICK_NAMES)
    assert second["seen"] == first["seen"]


def test_compute_tick_analyzing_job_progress_and_cancel_button(db):
    hw_box = [make_hw()]
    job = db.insert_job(make_job("jobtick0001", status="analyzing", progress=42.0, phase="Transcribiendo", message="Whisper en CPU"))
    first = tick_map(_compute_tick(db, hw_box, job.id, {}))
    assert "42%" in first["analysis_html"] and "Transcribiendo" in plain(first["analysis_html"])
    assert first["cancel_btn"]["interactive"] is True
    assert first["retry_btn"]["visible"] is False
    assert first["export_btn"]["interactive"] is False
    assert first["export_select"]["choices"] == [] and first["export_select"]["value"] == []
    assert "Transcripción pendiente" in first["transcript_html"]
    assert "El análisis aún está en curso" in plain(first["export_status_html"])
    assert "Todavía no hay clips exportados" in plain(first["exports_gallery_html"])

    again = tick_map(_compute_tick(db, hw_box, job.id, first["seen"]))
    assert all(again[name] == SKIP for name in TICK_NAMES)

    # Avanza el progreso: se actualizan los HTML de estado, pero no la lista de clips.
    db.update_job(job.id, progress=70.0, phase="Selección con IA", message="Ollama eligiendo momentos", updated_at="2026-12-25T22:00:05+00:00")
    moved = tick_map(_compute_tick(db, hw_box, job.id, again["seen"]))
    assert "70%" in moved["analysis_html"] and "Ollama eligiendo momentos" in moved["analysis_html"]
    assert moved["export_select"] == SKIP  # los clips no cambiaron: no se toca lo que el usuario marcó
    assert moved["dashboard_html"] != SKIP  # el dashboard muestra el progreso del trabajo
    assert moved["export_btn"]["interactive"] is False  # sigue sin poder exportarse mientras analiza
    assert moved["cancel_btn"]["interactive"] is True

    # El trabajo termina: el botón de exportar se activa y el de cancelar se desactiva.
    db.update_job(job.id, status="awaiting_review", progress=100.0, phase="Listo para revisar", message="Análisis completado.",
                  analysis_engine="ollama:modelo", updated_at="2026-12-25T22:00:10+00:00")
    db.insert_clip(make_clip("cliptick000", job.id, status="candidate"))
    finished = tick_map(_compute_tick(db, hw_box, job.id, moved["seen"]))
    assert "Listo para revisar" in plain(finished["analysis_html"])
    assert finished["cancel_btn"]["interactive"] is False
    assert finished["export_btn"]["interactive"] is True
    assert finished["retry_btn"]["visible"] is True
    assert [choice[1] for choice in finished["export_select"]["choices"]] == ["cliptick000"]
    assert finished["export_select"]["value"] == ["cliptick000"]


def test_compute_tick_awaiting_review_with_exported_clip(db, tmp_path):
    hw_box = [make_hw()]
    job = db.insert_job(make_job("jobtick0002"))
    candidate = db.insert_clip(make_clip("cliptick001", job.id, idx=0, selected=True, title="Candidato principal"))
    out_dir = tmp_path / "exports" / job.id
    out_dir.mkdir(parents=True)
    mp4, srt, thumb, meta = out_dir / "01_clip.mp4", out_dir / "01_clip.srt", tmp_path / "export_thumb.jpg", out_dir / "01_clip.metadata.json"
    for path in (mp4, srt, thumb, meta):
        path.write_bytes(b"x")
    exported = db.insert_clip(make_clip(
        "cliptick002", job.id, idx=1, title="Clip exportado <ok>", status="exported", selected=False, output_path=str(mp4),
        srt_path=str(srt), thumbnail_path=str(thumb), description="Descripción exportada",
    ))
    res = tick_map(_compute_tick(db, hw_box, job.id, {}))
    text = plain(res["analysis_html"])
    assert "Listo para revisar" in text and "Candidato principal" in text and "Clip exportado &lt;ok&gt;" in res["analysis_html"]
    assert "2 clip(s) candidato(s)" in text
    assert res["cancel_btn"]["interactive"] is False
    assert res["retry_btn"]["visible"] is False  # hay exportados: no se ofrece reintentar desde cero
    assert res["export_btn"]["interactive"] is True
    assert res["export_select"]["choices"][0][1] == candidate.id and res["export_select"]["choices"][1][1] == exported.id
    assert res["export_select"]["value"] == [candidate.id]  # solo los marcados con selected=True
    assert res["exp_clip_dd"]["choices"] == [(f"Clip 2: Clip exportado <ok> · 00:35", exported.id)]
    assert res["exp_clip_dd"]["value"] == exported.id
    assert res["exp_files"]["value"] == [str(mp4.resolve()), str(srt.resolve()), str(thumb.resolve()), str(meta.resolve())]
    assert "Clip exportado" in plain(res["exp_detail_html"]) and "#clave" in plain(res["exp_detail_html"])
    assert "1 clip(s) exportado(s)" in plain(res["exports_gallery_html"])
    assert "El análisis está listo." in plain(res["export_status_html"])

    # Si cambia la selección en la base (p. ej. al encolar una exportación), el tick no pisa
    # las casillas del usuario porque las opciones no han cambiado; un tick completo sí la refleja.
    db.set_clip_selection(job.id, [candidate.id, exported.id])
    unchanged = tick_map(_compute_tick(db, hw_box, job.id, res["seen"]))
    assert unchanged["export_select"] == SKIP
    full = tick_map(_compute_tick(db, hw_box, job.id, {}))
    assert full["export_select"]["value"] == [candidate.id, exported.id]

    # Renombrar un clip cambia las opciones y actualiza la lista (y la tarjeta de análisis).
    db.update_clip(candidate.id, title="Candidato renombrado")
    renamed = tick_map(_compute_tick(db, hw_box, job.id, res["seen"]))
    assert renamed["export_select"]["choices"][0][0].startswith("• Clip 1: Candidato renombrado")
    assert "Candidato renombrado" in plain(renamed["analysis_html"])

    # Un trabajo sin exportados pero listo para revisar sí permite reintentar.
    job2 = db.insert_job(make_job("jobtick0003"))
    db.insert_clip(make_clip("cliptick003", job2.id))
    res2 = tick_map(_compute_tick(db, hw_box, job2.id, res["seen"]))
    assert res2["retry_btn"]["visible"] is True
    assert res2["exp_clip_dd"]["choices"] == [] and res2["exp_files"]["value"] == []
    assert "Todavía no hay clips exportados" in plain(res2["exports_gallery_html"])


def test_compute_tick_failed_exporting_and_cancelled_states(db):
    hw_box = [make_hw()]
    failed_job = db.insert_job(make_job("jobtick0004", status="failed", error="Ollama no responde"))
    failed = tick_map(_compute_tick(db, hw_box, failed_job.id, {}))
    assert "Ollama no responde" in plain(failed["analysis_html"])
    assert failed["retry_btn"]["visible"] is True and failed["cancel_btn"]["interactive"] is False
    assert failed["export_btn"]["interactive"] is False

    exporting_job = db.insert_job(make_job("jobtick0005", status="exporting", progress=55.0, phase="Renderizando clip 1/2", message="Clip 1"))
    db.insert_clip(make_clip("cliptick004", exporting_job.id))
    exporting = tick_map(_compute_tick(db, hw_box, exporting_job.id, {}))
    assert "55%" in plain(exporting["export_status_html"]) and "Renderizando clip 1/2" in plain(exporting["export_status_html"])
    assert exporting["cancel_btn"]["interactive"] is True
    assert exporting["export_btn"]["interactive"] is False
    assert exporting["retry_btn"]["visible"] is False

    cancelled_job = db.insert_job(make_job("jobtick0006", status="cancelled", phase="Cancelado"))
    cancelled = tick_map(_compute_tick(db, hw_box, cancelled_job.id, {}))
    assert "Trabajo cancelado." in plain(cancelled["analysis_html"])
    assert cancelled["retry_btn"]["visible"] is True and cancelled["cancel_btn"]["interactive"] is False


def test_compute_tick_exported_clip_selected_preference_is_kept(db):
    """Si el usuario elige otro clip exportado en el desplegable, el tick no debe devolverlo al primero."""
    hw_box = [make_hw()]
    job = db.insert_job(make_job("jobtick0007", status="completed"))
    first = db.insert_clip(make_clip("cliptick005", job.id, idx=0, status="exported", output_path="/tmp/a.mp4", selected=False))
    second = db.insert_clip(make_clip("cliptick006", job.id, idx=1, status="exported", output_path="/tmp/b.mp4", selected=False))
    res = tick_map(_compute_tick(db, hw_box, job.id, {}))
    assert res["exp_clip_dd"]["value"] == first.id
    # El handler del desplegable guarda la elección en `seen["exp_chosen"]` (vía estado de la sesión).
    seen = dict(res["seen"])
    seen["exp_chosen"] = second.id
    again = tick_map(_compute_tick(db, hw_box, job.id, seen))
    assert again["exp_clip_dd"] == SKIP  # nada cambió: no se pisa la elección del usuario
    db.update_clip(second.id, title="Segundo renombrado")
    refreshed = tick_map(_compute_tick(db, hw_box, job.id, again["seen"]))
    assert refreshed["exp_clip_dd"]["value"] == second.id


# ====================================================== humo HTTP real con Gradio
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_status(url: str) -> int:
    try:
        with urllib.request.urlopen(url, timeout=10) as response:  # noqa: S310 - URL local de prueba
            response.read()
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


@requires_ffmpeg
def test_real_http_ui_flow_open_edit_export_and_delete(db, tmp_path, monkeypatch):
    """Arranca Gradio en un puerto libre y recorre el flujo con peticiones HTTP y gradio_client."""
    from gradio_client import Client

    from core.video_renderer import render_clip  # noqa: F401  (asegura que el renderizador está importable en el hilo)

    # Directorios aislados para todo lo que la UI genera al renderizar/exportar.
    previews, temp, thumbs = tmp_path / "previews", tmp_path / "temp", tmp_path / "thumbs"
    for path in (previews, temp, thumbs):
        path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(export_service, "PREVIEWS_DIR", previews)
    monkeypatch.setattr(export_service, "TEMP_DIR", temp)
    monkeypatch.setattr(export_service, "THUMBNAILS_DIR", thumbs)
    monkeypatch.setattr(ui_app, "detect_hardware", _FakeHardwarePatch(make_hw(ollama_models=["modelo-prueba"])))

    # Video y transcripción reales (sintéticos) dentro de tmp_path.
    video = make_video(tmp_path / "entrada.mp4", duration=12.0, width=640, height=360, fps=25)
    transcript = make_transcript(duration=12.0)
    transcript_path = tmp_path / "transcript.json"
    transcript_path.write_text(json.dumps(transcript, ensure_ascii=False), encoding="utf-8")
    settings = db.get_settings().model_copy(update={"export_dir": str(tmp_path / "exports")})
    db.save_settings(settings)

    job = db.insert_job(make_job(
        "jobhttp0001", filename="entrada.mp4", stored_path=str(video), duration_seconds=12.0, width=640, height=360, fps=25.0,
        transcript_path=str(transcript_path), analysis_engine="ollama:modelo-prueba", ollama_model="modelo-prueba",
    ))
    clip1 = db.insert_clip(make_clip("cliphttp001", job.id, idx=0, title="Clip editable", start=0.2, end=6.2, duration=6.0))
    clip2 = db.insert_clip(make_clip(
        "cliphttp002", job.id, idx=1, title="Clip exportado previo", start=6.0, end=11.5, duration=5.5, selected=False,
        status="exported", output_path=str(tmp_path / "exports" / job.id / "previo.mp4"),
    ))

    queue = JobQueue(db)
    queue.start()
    demo = build_ui(db, queue)
    demo.queue(default_concurrency_limit=8)
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    kwargs = launch_kwargs(db)
    kwargs["allowed_paths"] = list(kwargs["allowed_paths"]) + [str(tmp_path)]
    client = None
    try:
        demo.launch(server_name="127.0.0.1", server_port=port, inbrowser=False, quiet=True, prevent_thread_lock=True, **kwargs)
        # 1) La página se sirve de verdad y contiene la marca y las pestañas.
        with urllib.request.urlopen(base_url + "/", timeout=15) as response:  # noqa: S310
            assert response.status == 200
            page = response.read().decode("utf-8", errors="replace")
        assert "AutoClipper" in page and "ac-topbar" in page

        # 2) Solo se sirven archivos permitidos (storage, export_dir y tmp_path de la prueba).
        served = tmp_path / "exports" / job.id / "previo.mp4"
        served.parent.mkdir(parents=True, exist_ok=True)
        served.write_bytes(b"contenido-de-prueba")
        assert _http_status(f"{base_url}/gradio_api/file={served}") == 200
        assert _http_status(f"{base_url}/gradio_api/file=/etc/passwd") == 403
        assert _http_status(f"{base_url}/gradio_api/file={tmp_path}/../" + "../etc/passwd") == 403

        client = Client(base_url, verbose=False)
        # 3) Abrir proyecto desde el desplegable: devuelve el estado completo (tick + selección).
        opened = client.predict(pick=job.id, api_name="/on_open_project")
        assert len(opened) >= 10
        assert "entrada.mp4" in plain(opened[2]) and "Listo para revisar" in plain(opened[2])
        assert "Clip editable" in plain(opened[2]) and "Clip exportado previo" in plain(opened[2])
        select_update = opened[6]
        assert [choice[1] for choice in select_update["choices"]] == [clip1.id, clip2.id]
        assert select_update["value"] == [clip1.id]
        # El clip exportado previo aparece como descargable aunque su archivo no exista en disco.
        assert "Archivo no encontrado" in plain(opened[5]) or "previ" in plain(opened[5]) or "exportado" in plain(opened[5]).lower()

        # 4) Ir al editor carga los campos del primer clip.
        editor = client.predict(api_name="/on_goto_editor")
        assert editor[1] == "Clip editable" and float(editor[2]) == pytest.approx(0.2) and float(editor[3]) == pytest.approx(6.2)
        assert editor[4] == "educativo" and editor[5] == "blur" and int(float(editor[6])) == 5
        assert bool(editor[7]) is False and bool(editor[8]) is True

        # 5) Guardar cambios desde el editor (los tiempos se ajustan a palabras completas).
        saved = client.predict(
            "Clip editado desde la UI", 0.25, 5.9, "moderno", "centro", 4, True, False,
            "Video original de prueba", True, "both", api_name="/on_save_clip",
        )
        assert "Clip actualizado." in plain(saved[0])
        edited = db.get_clip(clip1.id)
        assert edited.title == "Clip editado desde la UI"
        assert edited.template == "moderno" and edited.framing_mode == "centro" and edited.zoom is True
        assert edited.remove_silences is False and edited.words_per_caption == 4
        assert edited.show_title is True and edited.title_source == "both"
        assert db.get_job(job.id).video_title == "Video original de prueba"
        assert 0.0 <= edited.start < 0.6 and 5.5 <= edited.end <= 6.3

        # 6) Exportar el clip desde la UI: se encola en la cola real y se renderiza en 1080×1920.
        queued = client.predict(selected_ids=[clip1.id], api_name="/on_export")
        assert "Exportación en cola" in plain(queued[4]) or "Exportando" in plain(queued[4])
        deadline = time.time() + 120
        while time.time() < deadline:
            current = db.get_job(job.id)
            if current.status in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.5)
        current = db.get_job(job.id)
        assert current.status == "completed", f"estado final inesperado: {current.status} / {current.error}"
        exported_clip = db.get_clip(clip1.id)
        assert exported_clip.status == "exported" and exported_clip.output_path
        out_mp4 = Path(exported_clip.output_path)
        assert out_mp4.is_file() and out_mp4.parent == tmp_path / "exports" / job.id
        assert Path(exported_clip.srt_path).is_file()
        assert Path(exported_clip.output_path).with_suffix(".metadata.json").is_file()
        probe = __import__("subprocess").run(
            [FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,codec_name",
             "-of", "json", str(out_mp4)], capture_output=True, text=True, check=True,
        )
        vstream = json.loads(probe.stdout)["streams"][0]
        assert (vstream["width"], vstream["height"], vstream["codec_name"]) == (1080, 1920, "h264")

        # 7) Volver a abrir el proyecto refleja la exportación (galería y descargas).
        reopened = client.predict(pick=job.id, api_name="/on_open_project")
        gallery_text = plain(reopened[5])
        assert "Clip editado desde la UI" in gallery_text and "1080×1920" in gallery_text
        exported_update = reopened[7]
        assert exported_update["value"] in {clip1.id, clip2.id}
        assert any(str(f).endswith((".mp4", ".srt", ".jpg", ".json")) for f in reopened[8]["value"])

        # 8) Eliminar la exportación recién creada: el clip vuelve a ser editable y los archivos desaparecen.
        deleted = client.predict(clip_id=clip1.id, api_name="/on_delete_export")
        assert db.get_clip(clip1.id).status == "candidate"
        assert db.get_clip(clip1.id).output_path is None
        assert not out_mp4.exists() and not Path(exported_clip.srt_path).exists()
        assert "Clip editable" not in plain(deleted[5]) or "Clip editado desde la UI" not in plain(deleted[5])
        assert "Clip editado desde la UI" in plain(deleted[2])  # sigue en el análisis como candidato

        # 9) Diagnosticar y probar Ollama desde Configuración responde con mensajes reales del handler.
        refreshed = client.predict(api_name="/on_refresh_hw")
        assert "Hardware y servicios locales" in plain(refreshed[0]) and "Ollama conectado" in plain(refreshed[1])
    finally:
        if client is not None:
            client.close()
        demo.close()
        queue.stop(timeout=3.0)
