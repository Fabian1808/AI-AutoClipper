"""Pruebas reales de edición, vista previa y exportación (FFmpeg/FFprobe de verdad).

Renderizan clips cortos (5-8 s) generados sintéticamente en resolución reducida
para que la suite sea rápida pero verifique el archivo final 1080x1920.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from config import AppSettings
from core.errors import AutoClipperError, ExportError
from core.video_loader import ffprobe_json
from database.models import Clip, Job
from services import export_service
from services.export_service import (
    _export_filename,
    delete_export,
    render_preview,
    run_export,
    update_clip_editor,
)
from services.job_context import TaskContext
from ui import renderers as R

from conftest import make_transcript, requires_ffmpeg


@pytest.fixture()
def env(tmp_path: Path, db, monkeypatch):
    previews = tmp_path / "previews"
    thumbs = tmp_path / "thumbs"
    temp = tmp_path / "temp"
    exports = tmp_path / "exports"
    for path in (previews, thumbs, temp, exports):
        path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(export_service, "PREVIEWS_DIR", previews)
    monkeypatch.setattr(export_service, "THUMBNAILS_DIR", thumbs)
    monkeypatch.setattr(export_service, "TEMP_DIR", temp)
    db.save_settings(AppSettings(export_dir=str(exports), export_encoder="auto", silence_min_duration=1.0, face_sample_fps=2.0))
    return {"previews": previews, "thumbs": thumbs, "temp": temp, "exports": exports}


def insert_job_and_clips(db, video: Path, transcript_file: Path, *, duration=12.0, max_duration=30.0) -> tuple[Job, list[Clip]]:
    job = db.insert_job(Job(
        id="jobexport001", video_hash="h", signature="s", filename=video.name, stored_path=str(video),
        duration_seconds=duration, width=640, height=360, fps=25, has_audio=True, video_codec="h264",
        audio_codec="aac", preset="general", min_duration=5.0, max_duration=max_duration, clip_count=2,
        whisper_model="tiny", ollama_model="modelo-test", language="es", output_quality="rapida",
        device="cpu", use_scene_detection=False, detected_language="es", transcript_path=str(transcript_file),
        analysis_engine="ollama:modelo-test", status="awaiting_review", progress=100.0, phase="Listo para revisar",
        export_dir=str(Path(db.get_settings().export_dir) / "jobexport001"),
    ))
    clips = [
        Clip(
            id="clip01aaaaaa", job_id=job.id, idx=0, start=0.0, end=6.0, duration=6.0,
            title="Clave para estudiar", description="Descripción de prueba con #estudio", hook="Gancho de prueba",
            summary="Resumen de prueba", category="consejo", keywords=["clave", "estudiar"],
            scores={"interes": 8.0, "claridad": 8.0, "coherencia": 8.0, "contexto": 8.0, "retencion": 8.0, "inicio": 8.0, "cierre": 8.0},
            composite_score=8.0, selected=True, template="impacto", framing_mode="auto", zoom=False,
            remove_silences=True, words_per_caption=4, status="candidate",
        ),
        Clip(
            id="clip02bbbbbb", job_id=job.id, idx=1, start=2.0, end=10.0, duration=8.0,
            title="Segundo clip de prueba", description="Otra descripción", keywords=["método"],
            composite_score=7.5, selected=True, template="moderno", framing_mode="blur", zoom=False,
            remove_silences=True, words_per_caption=5, status="candidate",
        ),
    ]
    clips = db.replace_clips(job.id, clips)
    return job, clips


# ------------------------------------------------------------------ editor
def test_update_clip_editor_snaps_to_words_and_validates(db, tmp_path, sample_video, transcript_path):
    job, clips = insert_job_and_clips(db, sample_video, transcript_path, max_duration=10.0)
    clip = clips[0]
    # 0.5 cae dentro de la primera palabra (0.2-0.62) y 8.1 dentro de una palabra que termina en 8.3.
    updated = update_clip_editor(
        db, clip.id, title="  Nuevo   título  ", start=0.5, end=8.1, template="neon",
        framing_mode="centro", zoom=True, remove_silences=False, words_per_caption=99,
    )
    assert updated.title == "Nuevo título"
    assert updated.start == 0.2
    assert updated.end == pytest.approx(8.3, abs=0.001)
    assert updated.template == "neon" and updated.framing_mode == "centro" and updated.zoom is True
    assert updated.remove_silences is False
    assert updated.words_per_caption == 8  # clampeado a 2..8
    assert updated.preview_path is None
    # Validaciones reales
    with pytest.raises(AutoClipperError, match="título"):
        update_clip_editor(db, clip.id, title="   ", start=0, end=6, template="moderno", framing_mode="auto",
                           zoom=False, remove_silences=True, words_per_caption=4)
    with pytest.raises(AutoClipperError, match="Plantilla"):
        update_clip_editor(db, clip.id, title="T", start=0, end=6, template="inventada", framing_mode="auto",
                           zoom=False, remove_silences=True, words_per_caption=4)
    with pytest.raises(AutoClipperError, match="encuadre"):
        update_clip_editor(db, clip.id, title="T", start=0, end=6, template="moderno", framing_mode="inventado",
                           zoom=False, remove_silences=True, words_per_caption=4)
    with pytest.raises(AutoClipperError, match="mayor que el inicio"):
        update_clip_editor(db, clip.id, title="T", start=6, end=3, template="moderno", framing_mode="auto",
                           zoom=False, remove_silences=True, words_per_caption=4)
    with pytest.raises(AutoClipperError, match="demasiado corto"):
        update_clip_editor(db, clip.id, title="T", start=2.0, end=3.0, template="moderno", framing_mode="auto",
                           zoom=False, remove_silences=True, words_per_caption=4)
    with pytest.raises(AutoClipperError, match="supera el máximo"):
        update_clip_editor(db, clip.id, title="T", start=0, end=12, template="moderno", framing_mode="auto",
                           zoom=False, remove_silences=True, words_per_caption=4)
    with pytest.raises(AutoClipperError, match="no existe"):
        update_clip_editor(db, "inexistente", title="T", start=0, end=6, template="moderno", framing_mode="auto",
                           zoom=False, remove_silences=True, words_per_caption=4)


def test_exported_clip_cannot_be_edited(db, tmp_path, sample_video, transcript_path):
    job, clips = insert_job_and_clips(db, sample_video, transcript_path)
    db.update_clip(clips[0].id, status="exported", output_path=str(tmp_path / "x.mp4"))
    with pytest.raises(AutoClipperError, match="ya está exportado"):
        update_clip_editor(db, clips[0].id, title="T", start=0, end=6, template="moderno", framing_mode="auto",
                           zoom=False, remove_silences=True, words_per_caption=4)


# ----------------------------------------------------------------- previews
@requires_ffmpeg
def test_render_preview_real_with_zoom_and_framing_fallback(db, env, sample_video, transcript_path):
    job, clips = insert_job_and_clips(db, sample_video, transcript_path)
    clip = clips[0]
    # 1) Centro + zoom dinámico (ejercita zoompan y recorte central)
    update_clip_editor(db, clip.id, title="Vista previa con zoom", start=0.2, end=6.2, template="moderno",
                       framing_mode="centro", zoom=True, remove_silences=True, words_per_caption=4)
    result = render_preview(db, job.id, clip.id)
    out = Path(result.output_path)
    assert out.is_file() and out.parent == env["previews"] / job.id
    assert Path(result.srt_path).is_file()
    probe = ffprobe_json(out)
    vstream = next(s for s in probe["streams"] if s["codec_type"] == "video")
    astream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
    assert (vstream["width"], vstream["height"]) == (540, 960)
    assert vstream["codec_name"] == "h264"
    assert astream["codec_name"] == "aac"
    assert result.framing_used == "centro"
    # El editor ajusta los límites a palabras completas (6.2 cae dentro de una palabra):
    # el rango real queda en ~6.16-6.38 s y sin silencios eliminados (los huecos son de 0.06 s).
    edited = db.get_clip(clip.id)
    assert 6.0 <= edited.end - edited.start <= 6.5
    assert result.planned_duration == pytest.approx(edited.end - edited.start, abs=0.05)
    assert result.actual_duration == pytest.approx(result.planned_duration, abs=0.35)
    assert result.cue_count >= 2
    assert result.removed_silence_seconds == 0.0
    stored = db.get_clip(clip.id)
    assert stored.preview_path == result.output_path
    assert stored.status == "candidate"
    first_output = out

    # 2) Auto sin rostros -> debe caer a fondo desenfocado, sin zoom y limpiar la vista previa anterior.
    update_clip_editor(db, clip.id, title="Vista previa blur", start=0.2, end=6.2, template="minimal",
                       framing_mode="auto", zoom=False, remove_silences=True, words_per_caption=4)
    result2 = render_preview(db, job.id, clip.id)
    out2 = Path(result2.output_path)
    assert out2.is_file() and out2 != first_output
    assert result2.framing_used == "blur"
    assert result2.cue_count >= 2
    assert not first_output.exists()  # se eliminó la vista previa anterior del clip
    assert not first_output.with_suffix(".srt").exists()
    probe2 = ffprobe_json(out2)
    vstream2 = next(s for s in probe2["streams"] if s["codec_type"] == "video")
    assert (vstream2["width"], vstream2["height"]) == (540, 960)
    assert db.get_clip(clip.id).preview_path == str(out2)


@requires_ffmpeg
def test_render_preview_face_framing_uses_piecewise_face_crop(db, env, sample_video, transcript_path, monkeypatch):
    """Ejercita el camino real de render con encuadre `rostro` (plan de seguimiento simulado)."""
    import core.video_renderer as renderer
    from core.frame_planner import FaceTrackPlan

    job, clips = insert_job_and_clips(db, sample_video, transcript_path)
    clip = clips[0]
    update_clip_editor(db, clip.id, title="Encuadre con rostro", start=0.2, end=6.2, template="moderno",
                       framing_mode="rostro", zoom=False, remove_silences=True, words_per_caption=4)
    calls: list[dict] = []

    def fake_plan(video_path, *, keep_ranges, output_duration, source_width, source_height,
                  source_fps=30.0, sample_fps=2.0, cancel_check=None):
        calls.append({"keep_ranges": keep_ranges, "output_duration": output_duration, "width": source_width})
        return FaceTrackPlan(
            True, 202, points=[(0.0, 200.0), (3.0, 330.0), (round(output_duration, 3), 260.0)],
            detections=12, samples=12, confidence=1.0, reason="seguimiento facial de prueba (12/12)",
        )

    monkeypatch.setattr(renderer, "plan_face_tracking", fake_plan)
    result = render_preview(db, job.id, clip.id)
    out = Path(result.output_path)
    assert out.is_file() and Path(result.srt_path).is_file()
    assert calls and calls[0]["width"] == 640 and calls[0]["output_duration"] > 6.0
    assert result.framing_used == "rostro"
    assert result.face_detected is True
    assert result.face_confidence == 1.0
    assert any("seguimiento facial" in note for note in result.notes)
    # El script de filtros usa el recorte 9:16 siguiendo la trayectoria facial (x(t) por tramos).
    filter_file = env["temp"] / job.id / "preview" / clip.id / f"{out.stem}.filter.txt"
    script = filter_file.read_text(encoding="utf-8")
    assert "crop=w=202:h=ih:x='if(lt(t,3.000)" in script
    assert "scale=540:960:flags=lanczos" in script
    assert "zoompan" not in script
    probe = ffprobe_json(out)
    vstream = next(s for s in probe["streams"] if s["codec_type"] == "video")
    assert (vstream["width"], vstream["height"]) == (540, 960)
    assert db.get_clip(clip.id).preview_path == result.output_path


# ------------------------------------------------------------------- export
@requires_ffmpeg
def test_full_export_creates_real_1080x1920_files_and_manifest(db, env, sample_video, transcript_path):
    job, clips = insert_job_and_clips(db, sample_video, transcript_path)
    clip = clips[0]
    db.set_clip_selection(job.id, [clip.id])
    ctx = TaskContext(db=db, job_id=job.id)
    progress_seen: list[tuple[float, str, str]] = []
    original_progress = ctx.progress

    def tracking_progress(percent, phase, message="", **fields):
        progress_seen.append((percent, phase, message))
        original_progress(percent, phase, message, **fields)

    ctx.progress = tracking_progress  # type: ignore[method-assign]
    run_export(db, ctx, [clip.id])

    done = db.get_job(job.id)
    assert done.status == "completed"
    assert done.phase == "Exportación completada"
    assert done.progress == 100.0
    assert done.error is None
    assert done.completed_at
    assert done.timings["export"] > 0
    assert "1/1 clip(s) exportado(s)" in done.message

    exported = db.get_clip(clip.id)
    assert exported.status == "exported"
    assert exported.export_error is None
    out = Path(exported.output_path)
    srt = Path(exported.srt_path)
    thumb = Path(exported.thumbnail_path)
    assert out.is_file() and srt.is_file() and thumb.is_file()
    export_root = env["exports"] / job.id
    assert out.parent == export_root
    assert out.name == _export_filename(exported)
    assert out.name.startswith("01_clave-para-estudiar_") and out.name.endswith(".mp4")
    assert thumb.parent == env["thumbs"]
    assert thumb.name == f"export_{job.id}_{clip.id}.jpg"

    # Verificación real del MP4 final con FFprobe.
    probe = ffprobe_json(out)
    vstream = next(s for s in probe["streams"] if s["codec_type"] == "video")
    astream = next(s for s in probe["streams"] if s["codec_type"] == "audio")
    assert (vstream["width"], vstream["height"]) == (1080, 1920)
    assert vstream["codec_name"] == "h264"
    assert vstream["pix_fmt"] == "yuv420p"
    assert vstream["r_frame_rate"] == "30/1"
    assert astream["codec_name"] == "aac"
    assert int(astream["sample_rate"]) == 48000
    assert astream["channels"] == 2
    duration = float(probe["format"]["duration"])
    assert 5.6 <= duration <= 6.4
    assert out.stat().st_size > 50_000

    # SRT independiente y sincronizado con la duración editada.
    srt_text = srt.read_text(encoding="utf-8")
    assert "-->" in srt_text and "clave" in srt_text.lower()
    for line in srt_text.splitlines():
        if "-->" in line:
            end = line.split("-->")[1].strip()
            h, m, s = end.split(":")
            assert int(h) * 3600 + int(m) * 60 + float(s.replace(",", ".")) <= duration + 0.05

    # Metadatos y manifiesto en la carpeta del proyecto.
    meta_path = out.with_suffix(".metadata.json")
    manifest_path = export_root / "manifest.json"
    assert meta_path.is_file() and manifest_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["title"] == "Clave para estudiar"
    assert meta["source_video"] == sample_video.name
    assert meta["source_start"] == 0.0 and meta["source_end"] == 6.0
    assert meta["template"] == "impacto"
    assert meta["framing_mode"] == "auto" and meta["framing_used"] == "blur"
    assert meta["zoom"] is False
    assert meta["encoder"] in {"h264_nvenc", "libx264"}
    assert meta["preset"] == "general" and meta["analysis_engine"] == "ollama:modelo-test"
    assert meta["output_duration"] == pytest.approx(duration, abs=0.1)
    assert meta["files"]["video"] == out.name
    assert meta["files"]["subtitles_srt"] == srt.name
    assert meta["files"]["thumbnail"] == thumb.name
    assert meta["files"]["metadata"] == meta_path.name
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["job_id"] == job.id
    assert len(manifest["clips"]) == 1
    assert manifest["clips"][0]["file"] == out.name
    assert manifest["clips"][0]["subtitles"] == srt.name
    assert manifest["failures"] == []

    # Progreso real reportado durante la exportación.
    assert progress_seen[0][1] == "Preparando exportación"
    assert any(phase == "Renderizando clip 1/1" for _pct, phase, _msg in progress_seen)

    # Archivos disponibles para descarga en la UI.
    files = R.export_file_list(exported)
    assert {Path(f).name for f in files} == {out.name, srt.name, thumb.name, meta_path.name}
    assert all(Path(f).is_file() for f in files)
    listed = db.list_exported_clips()
    assert [c["id"] for c in listed] == [clip.id]
    # La UI representa el exportado con miniatura y detalle.
    assert "exportado" in R.render_export_detail(done, exported).lower()
    assert exported.title in R.render_export_gallery(done, db.get_clips(job.id))


@requires_ffmpeg
def test_export_two_clips_with_second_failure_isolated(db, env, sample_video, transcript_path, monkeypatch):
    from core.errors import RenderingError

    job, clips = insert_job_and_clips(db, sample_video, transcript_path)
    real_render = export_service.render_clip

    def flaky_render(req, progress_cb=None, cancel_check=None):
        if req.title == "Clip roto":
            raise RenderingError("fallo simulado de renderizado en el segundo clip")
        return real_render(req, progress_cb=progress_cb, cancel_check=cancel_check)

    monkeypatch.setattr(export_service, "render_clip", flaky_render)
    db.update_clip(clips[1].id, title="Clip roto")
    ctx = TaskContext(db=db, job_id=job.id)
    run_export(db, ctx, [clips[0].id, clips[1].id])
    done = db.get_job(job.id)
    assert done.status == "completed"
    assert done.phase == "Exportación completada con incidencias"
    assert "1/2 clip(s) exportado(s)" in done.message and "1 falló" in done.message
    first = db.get_clip(clips[0].id)
    second = db.get_clip(clips[1].id)
    assert first.status == "exported" and Path(first.output_path).is_file()
    assert second.status == "failed" and second.export_error
    assert second.output_path is None
    manifest = json.loads((env["exports"] / job.id / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["clips"]) == 1
    assert len(manifest["failures"]) == 1


@requires_ffmpeg
def test_export_without_selected_clips_fails_cleanly(db, env, sample_video, transcript_path):
    job, clips = insert_job_and_clips(db, sample_video, transcript_path)
    db.set_clip_selection(job.id, [])
    ctx = TaskContext(db=db, job_id=job.id)
    with pytest.raises(ExportError, match="No hay clips seleccionados"):
        run_export(db, ctx, [])
    for clip in db.get_clips(job.id):
        assert clip.status == "candidate"
        assert clip.output_path is None


@requires_ffmpeg
def test_export_is_cancellable_before_start(db, env, sample_video, transcript_path):
    from core.errors import JobCancelled

    job, clips = insert_job_and_clips(db, sample_video, transcript_path)
    ctx = TaskContext(db=db, job_id=job.id)
    ctx.cancel_event.set()
    with pytest.raises(JobCancelled):
        run_export(db, ctx, [clips[0].id])
    assert db.get_clip(clips[0].id).status == "candidate"


@requires_ffmpeg
def test_delete_export_removes_generated_files_and_restores_state(db, env, sample_video, transcript_path):
    job, clips = insert_job_and_clips(db, sample_video, transcript_path)
    clip = clips[0]
    run_export(db, TaskContext(db=db, job_id=job.id), [clip.id])
    exported = db.get_clip(clip.id)
    out, srt, thumb = Path(exported.output_path), Path(exported.srt_path), Path(exported.thumbnail_path)
    meta = out.with_suffix(".metadata.json")
    assert all(p.is_file() for p in (out, srt, thumb, meta))
    # Mientras el trabajo figura como exportando no se permite borrar.
    db.update_job(job.id, status="exporting")
    with pytest.raises(AutoClipperError, match="exportación en curso"):
        delete_export(db, clip.id)
    db.update_job(job.id, status="completed")
    removed = delete_export(db, clip.id)
    assert removed.status == "candidate"
    assert removed.output_path is None and removed.srt_path is None and removed.thumbnail_path is None
    assert not out.exists() and not srt.exists() and not thumb.exists() and not meta.exists()
    assert sample_video.exists()  # el original nunca se toca
    after = db.get_job(job.id)
    assert after.status == "awaiting_review"
    assert after.completed_at is None
    with pytest.raises(AutoClipperError, match="no tiene una exportación"):
        delete_export(db, clip.id)


@requires_ffmpeg
def test_delete_export_refuses_paths_outside_its_export_folder(db, env, sample_video, transcript_path, tmp_path):
    job, clips = insert_job_and_clips(db, sample_video, transcript_path)
    victim = tmp_path / "no-borrar.mp4"
    victim.write_bytes(b"importante")
    db.update_clip(clips[0].id, status="exported", output_path=str(victim))
    with pytest.raises(AutoClipperError, match="no se eliminó nada"):
        delete_export(db, clips[0].id)
    assert victim.exists() and victim.read_bytes() == b"importante"


def test_export_filename_is_descriptive_and_safe():
    clip = Clip(id="abcdef123456", job_id="j", idx=2, start=0, end=10, title="¡Atención! Aprender rápido: 3 claves / método")
    name = _export_filename(clip)
    assert name.startswith("03_atencion-aprender-rapido-3-claves-metodo_")
    assert name.endswith("abcdef.mp4")
    assert " " not in name and "¡" not in name and "/" not in name
    no_title = Clip(id="abcdef123456", job_id="j", idx=0, start=0, end=10, title="!!!")
    assert _export_filename(no_title).startswith("01_clip_abcdef.mp4")


@requires_ffmpeg
def test_create_manual_clip_and_build_export_zip(db, env, sample_video, transcript_path):
    import zipfile

    job, _clips = insert_job_and_clips(db, sample_video, transcript_path)
    manual = export_service.create_manual_clip(
        db, job.id, start=0.3, end=6.1, title="Clip creado a mano",
    )
    assert manual.category == "manual"
    assert manual.idx == 2
    assert manual.title == "Clip creado a mano"
    assert manual.duration >= 3.0

    # Exportar el clip manual y empaquetarlo en ZIP junto con sidecars.
    run_export(db, TaskContext(db=db, job_id=job.id), [manual.id])
    zip_path = export_service.build_export_zip(db, job.id)
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
    assert "manifest.json" in names
    assert any(n.endswith(".mp4") for n in names)
    assert any(n.endswith(".srt") for n in names)
    assert any(n.endswith(".metadata.json") for n in names)
    assert "transcript.json" in names


@requires_ffmpeg
def test_subtitle_overrides_and_bg_music_ducking_render(db, env, sample_video, transcript_path, tmp_path):
    import subprocess

    job, clips = insert_job_and_clips(db, sample_video, transcript_path)
    clip = clips[0]
    raw_text = export_service.load_clip_subtitles_text(db, clip.id)
    assert "|" in raw_text
    first_id = raw_text.splitlines()[0].split("|", 1)[0].strip()
    saved = export_service.save_clip_subtitle_overrides(db, clip.id, f"{first_id} | PALABRAEDITADA")
    assert saved.subtitle_overrides == {first_id: "PALABRAEDITADA"}

    # Crear pista de música sintética de 3 s (se repite con -stream_loop).
    bgm = tmp_path / "bgm.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=3", str(bgm)],
        check=True,
    )
    settings = db.get_settings()
    settings.bg_music_path = str(bgm)
    settings.bg_music_volume = 0.15
    db.save_settings(settings)

    run_export(db, TaskContext(db=db, job_id=job.id), [clip.id])
    exported = db.get_clip(clip.id)
    assert exported.status == "exported"
    assert Path(exported.output_path).is_file()
    srt_text = Path(exported.srt_path).read_text(encoding="utf-8")
    assert "PALABRAEDITADA" in srt_text
