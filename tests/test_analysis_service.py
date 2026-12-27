"""Pruebas del pipeline de análisis (transcripción con caché, escenas, Ollama simulado).

Sustituyen Ollama, Whisper y PySceneDetect por dobles controlados, pero usan el
video real, la extracción de audio real con FFmpeg, la caché real en disco y
la base SQLite real. El flujo completo con Ollama y Whisper reales se validó
aparte (ver README, sección de pruebas).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai.response_validator import CandidateScores, ClipMetadataResponse, RawCandidate, RawClipResponse, VideoTitleResponse
from config import AppSettings
from core.errors import AnalysisError, AutoClipperError, JobCancelled
from core.moment_analyzer import collect_words
from core.scene_detector import SceneDetectionResult
from core.transcriber import TranscriptionResult
from database.models import Clip, Job
from services import analysis_service, export_service, transcription_service
from services.analysis_service import run_analysis
from services.job_context import TaskContext
from services.transcription_service import TranscriptionService

from conftest import make_transcript, make_video, requires_ffmpeg

FULL_SCORES = {"interes": 8, "claridad": 8, "coherencia": 8, "contexto": 8, "retencion": 8, "inicio": 8, "cierre": 8}


def make_job(job_id: str, video: Path, *, video_hash: str = "hash-analisis", **overrides) -> Job:
    data = dict(
        id=job_id, video_hash=video_hash, signature=f"sig-{job_id}", filename=video.name,
        stored_path=str(video), duration_seconds=12.0, width=640, height=360, fps=25.0, has_audio=True,
        video_codec="h264", audio_codec="aac", preset="educativo", min_duration=5.0, max_duration=15.0,
        clip_count=2, whisper_model="tiny", ollama_model="fake-model", language="es", output_quality="rapida",
        device="cpu", use_scene_detection=True, status="queued", progress=0.0, phase="En cola",
    )
    data.update(overrides)
    return Job(**data)


class FakeOllamaClient:
    """Doble del cliente Ollama: responde con candidatos válidos y ejecuta el post-validador real."""

    available = True
    unavailable_message = "El modelo 'fake-model' no está instalado en Ollama."
    clips_payload = [
        {"start": 0.5, "end": 12.0, "title": "Primer momento", "description": "Descripción uno", "hook": "Gancho",
         "summary": "Resumen uno", "category": "consejo", "keywords": ["clave", "práctica"], "scores": FULL_SCORES},
        {"start": 22.0, "end": 34.0, "title": "Segundo momento", "description": "Descripción dos", "hook": "",
         "summary": "Resumen dos", "category": "explicacion", "keywords": ["método"], "scores": FULL_SCORES},
    ]

    def __init__(self, base_url, model, **kwargs):
        self.base_url = base_url
        self.model = model
        self.kwargs = kwargs
        self.closed = False
        FakeOllamaClient.instances.append(self)

    def check_model_available(self):
        if FakeOllamaClient.available:
            return True, "Modelo disponible."
        return False, FakeOllamaClient.unavailable_message

    def close(self):
        self.closed = True

    def generate_json(self, system_prompt, user_prompt, response_model, *, post_validator=None, **kwargs):
        assert "JSON" in system_prompt
        if response_model is RawClipResponse:
            response = response_model(clips=[RawCandidate(**item) for item in FakeOllamaClient.clips_payload])
        elif response_model is ClipMetadataResponse:
            response = response_model(
                title="Título regenerado", description="Descripción regenerada con #etiqueta",
                hook="Gancho regenerado", keywords=["clave", "método"],
            )
        elif response_model is VideoTitleResponse:
            response = response_model(title="Título general del video")
        else:  # pragma: no cover
            raise AssertionError(f"Modelo de respuesta inesperado: {response_model}")
        if post_validator is not None:
            response = post_validator(response)
        return response, json.dumps({"clips": FakeOllamaClient.clips_payload}, ensure_ascii=False)


@pytest.fixture()
def pipeline(tmp_path: Path, db, monkeypatch):
    """Aísla directorios y sustituye transcripción, escenas y Ollama por dobles."""
    cache = tmp_path / "cache"
    previews = tmp_path / "previews"
    temp = tmp_path / "temp"
    for path in (cache, previews, temp):
        path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(analysis_service, "CACHE_DIR", cache)
    monkeypatch.setattr(analysis_service, "PREVIEWS_DIR", previews)
    monkeypatch.setattr(analysis_service, "TEMP_DIR", temp)
    monkeypatch.setattr(transcription_service, "CACHE_DIR", cache)
    monkeypatch.setattr(transcription_service, "TEMP_DIR", temp)

    state = {"scene_calls": [], "transcribe_calls": []}

    def fake_detect_scenes(video_path, *, duration, fps=25.0, progress_cb=None, **kwargs):
        state["scene_calls"].append(str(video_path))
        if progress_cb:
            progress_cb(1.0, "Escenas detectadas.")
        return SceneDetectionResult(
            scenes=[{"start": 0.0, "end": 4.0}, {"start": 4.0, "end": max(4.0, duration)}], cuts=[4.0], note=""
        )

    def fake_transcribe(wav_path, *, video_duration, model_size="small", requested_device="auto",
                        compute_type="auto", language=None, progress_cb=None, cancel_check=None):
        state["transcribe_calls"].append({"wav": str(wav_path), "model": model_size, "language": language})
        if progress_cb:
            progress_cb(0.5, "Transcribiendo…")
            progress_cb(1.0, "Transcripción completada.")
        transcript = make_transcript(duration=video_duration)
        transcript["language"] = "es"
        return TranscriptionResult(
            transcript=transcript, device="cpu", compute_type="int8",
            note="Whisper ejecutado en CPU (prueba).",
        )

    FakeOllamaClient.available = True
    FakeOllamaClient.instances = []
    monkeypatch.setattr(analysis_service, "detect_scenes", fake_detect_scenes)
    monkeypatch.setattr(transcription_service, "transcribe_audio", fake_transcribe)
    monkeypatch.setattr(analysis_service, "OllamaClient", FakeOllamaClient)
    monkeypatch.setattr(export_service, "OllamaClient", FakeOllamaClient)
    return {"cache": cache, "previews": previews, "temp": temp, "state": state, "tmp": tmp_path}


@requires_ffmpeg
def test_run_analysis_success_persists_clips_and_reuses_cache(pipeline, db, tmp_path):
    # Video de 40 s para que quepan dos clips de 10-20 s bien separados.
    long_video = make_video(tmp_path / "long_40s.mp4", duration=40.0, width=480, height=270)
    job_opts = dict(duration_seconds=40.0, width=480, height=270, min_duration=10.0, max_duration=20.0)
    job1 = db.insert_job(make_job("jobanalisis01", long_video, **job_opts))
    db.insert_clip(Clip(id="viejo0", job_id=job1.id, idx=0, start=0, end=5, duration=5, status="candidate"))
    ctx = TaskContext(db=db, job_id=job1.id)
    seen: list[tuple[float, str]] = []
    original_progress = ctx.progress

    def tracking(percent, phase, message="", **fields):
        seen.append((percent, phase))
        original_progress(percent, phase, message, **fields)

    ctx.progress = tracking  # type: ignore[method-assign]
    run_analysis(db, ctx)

    done = db.get_job(job1.id)
    assert done.status == "awaiting_review"
    assert done.progress == 100.0
    assert done.phase == "Listo para revisar"
    assert done.error is None
    assert done.analysis_engine == "ollama:fake-model"
    assert done.analysis_path and Path(done.analysis_path).is_file()
    assert Path(done.analysis_path).parent == pipeline["temp"] / job1.id
    assert done.transcript_path and Path(done.transcript_path).is_file()
    assert Path(done.transcript_path).with_suffix(".srt").is_file()
    assert (pipeline["temp"] / job1.id / "transcript.txt").is_file()
    assert done.detected_language == "es"
    assert set(done.timings) == {"scene_detection", "transcription", "ai_analysis", "total"}
    assert all(value >= 0 for value in done.timings.values())
    assert "Whisper ejecutado en CPU" in done.message

    # Los clips viejos se reemplazaron por los nuevos candidatos con los ajustes del preset.
    clips = db.get_clips(job1.id)
    assert len(clips) == 2
    assert {c.id for c in clips}.isdisjoint({"viejo0"})
    # El orden es por puntuación compuesta; ambos momentos deben estar presentes.
    assert {c.title for c in clips} == {"Primer momento", "Segundo momento"}
    for clip in clips:
        assert clip.status == "candidate" and clip.selected is True
        # Ajustes de edición heredados del preset educativo.
        assert clip.template == "educativo"
        assert clip.framing_mode == "blur"
        assert clip.zoom is False
        assert clip.words_per_caption == 5
        assert 10.0 - 1e-6 <= clip.duration <= 20.0 + 1e-6
        assert 0.0 <= clip.start < clip.end <= 40.0
        assert clip.composite_score > 0
        assert clip.keywords
        assert clip.description and clip.summary
    primer_clip = next(c for c in clips if c.title == "Primer momento")
    assert {"clave", "práctica"} <= set(primer_clip.keywords)
    assert primer_clip.start < 1.0 and primer_clip.end <= 22.0  # no se solapa con el segundo

    payload = json.loads(Path(done.analysis_path).read_text(encoding="utf-8"))
    assert payload["engine"] == "ollama:fake-model"
    assert payload["model"] == "fake-model"
    assert payload["preset"] == "educativo"
    assert payload["scene_count"] == 2 and payload["scene_cuts"] == [4.0]
    assert payload["transcription_cached"] is False
    assert payload["transcription_device"] == "cpu"
    assert len(payload["candidates"]) == 2
    assert payload["options"] == {"min_duration": 10.0, "max_duration": 20.0, "clip_count": 2}

    assert len(pipeline["state"]["scene_calls"]) == 1
    assert len(pipeline["state"]["transcribe_calls"]) == 1
    assert pipeline["state"]["transcribe_calls"][0]["model"] == "tiny"
    assert pipeline["state"]["transcribe_calls"][0]["language"] == "es"
    assert (pipeline["cache"] / "hash-analisis" / "scenes.json").is_file()
    assert (pipeline["cache"] / "hash-analisis" / "audio16k.wav").is_file()
    assert (pipeline["cache"] / "hash-analisis" / "transcript_v1_tiny_es.json").is_file()
    assert FakeOllamaClient.instances[-1].closed is True
    # Progreso monótono real reportado durante el pipeline (el 100 % final lo fija la fase de guardado).
    percents = [pct for pct, _phase in seen]
    assert percents == sorted(percents)
    assert seen[0] == (2.0, "Preparando análisis")
    assert any(phase == "Transcripción lista" for _pct, phase in seen)
    assert seen[-1] == (94.0, "Guardando candidatos")

    # Segundo trabajo con el mismo video: reutiliza escenas y transcripción de la caché (no vuelve a transcribir).
    job2 = db.insert_job(make_job("jobanalisis02", long_video, **job_opts))
    run_analysis(db, TaskContext(db=db, job_id=job2.id))
    done2 = db.get_job(job2.id)
    assert done2.status == "awaiting_review"
    assert done2.timings["scene_detection"] == 0.0
    assert "Transcripción reutilizada desde la caché del video." in done2.message
    assert len(pipeline["state"]["scene_calls"]) == 1
    assert len(pipeline["state"]["transcribe_calls"]) == 1
    payload2 = json.loads(Path(done2.analysis_path).read_text(encoding="utf-8"))
    assert payload2["transcription_cached"] is True
    assert payload2["engine"] == "ollama:fake-model"
    assert len(db.get_clips(job2.id)) == 2


@requires_ffmpeg
def test_run_analysis_without_model_fails_unless_explicit_fallback(pipeline, db, sample_video):
    FakeOllamaClient.available = False
    job = db.insert_job(make_job("jobsinmodelo1", sample_video, video_hash="hash-sin-modelo"))
    settings = db.get_settings()
    assert settings.allow_heuristic_fallback is False
    with pytest.raises(AnalysisError, match="No se puede usar el modelo de Ollama"):
        run_analysis(db, TaskContext(db=db, job_id=job.id))
    current = db.get_job(job.id)
    assert current.status == "analyzing"  # el fallo definitivo lo registra la cola
    assert db.get_clips(job.id) == []

    # Con el fallback habilitado explícitamente, se generan candidatos etiquetados como heurísticos.
    db.save_settings(settings.model_copy(update={"allow_heuristic_fallback": True}))
    job2 = db.insert_job(make_job("jobheuristico1", sample_video, video_hash="hash-heuristica"))
    run_analysis(db, TaskContext(db=db, job_id=job2.id))
    done = db.get_job(job2.id)
    assert done.status == "awaiting_review"
    assert done.analysis_engine == "heuristic_fallback"
    assert "HEURÍSTICA" in done.message and "sin IA" in done.message
    clips = db.get_clips(job2.id)
    assert 1 <= len(clips) <= 2
    for clip in clips:
        assert 5.0 - 1e-6 <= clip.duration <= 15.0 + 1e-6
        assert clip.title and clip.composite_score >= 4.0
        assert (clip.template, clip.framing_mode, clip.zoom, clip.words_per_caption) == ("educativo", "blur", False, 5)
    payload = json.loads(Path(done.analysis_path).read_text(encoding="utf-8"))
    assert payload["engine"] == "heuristic_fallback"
    assert "fallback_reason" in payload["diagnostics"]
    assert payload["chunk_errors"]


@requires_ffmpeg
def test_run_analysis_cancel_before_start_raises_and_keeps_no_clips(pipeline, db, sample_video):
    job = db.insert_job(make_job("jobcancelado1", sample_video, video_hash="hash-cancel"))
    ctx = TaskContext(db=db, job_id=job.id)
    ctx.cancel_event.set()
    with pytest.raises(JobCancelled):
        run_analysis(db, ctx)
    assert db.get_clips(job.id) == []
    assert pipeline["state"]["scene_calls"] == []
    assert pipeline["state"]["transcribe_calls"] == []


@requires_ffmpeg
def test_run_analysis_missing_job_is_noop(pipeline, db):
    run_analysis(db, TaskContext(db=db, job_id="no-existe"))
    assert db.get_clips("no-existe") == []


# ------------------------------------------------------------- TranscriptionService
def test_cached_transcript_validation(tmp_path: Path, db, sample_video):
    service = TranscriptionService(db)
    job = make_job("jobcache1", sample_video, language="es")
    path = tmp_path / "cache.json"
    assert service._load_cached_transcript(path, job) is None
    path.write_text("{json roto", encoding="utf-8")
    assert service._load_cached_transcript(path, job) is None
    path.write_text(json.dumps({"segments": [], "duration": 12.0, "language": "es"}), encoding="utf-8")
    assert service._load_cached_transcript(path, job) is None
    valid = make_transcript(12.0)
    path.write_text(json.dumps(valid), encoding="utf-8")
    loaded = service._load_cached_transcript(path, job)
    assert loaded is not None and loaded["language"] == "es"
    # Duración incompatible (>2 s de diferencia) o idioma distinto: se ignora la caché.
    other_duration = make_transcript(12.0)
    other_duration["duration"] = 40.0
    path.write_text(json.dumps(other_duration), encoding="utf-8")
    assert service._load_cached_transcript(path, job) is None
    other_lang = make_transcript(12.0)
    other_lang["language"] = "en"
    path.write_text(json.dumps(other_lang), encoding="utf-8")
    assert service._load_cached_transcript(path, job) is None
    # language="auto" acepta cualquier idioma guardado.
    assert service._load_cached_transcript(path, make_job("j", sample_video, language="auto")) is not None


# --------------------------------------------------- regeneración de metadatos
@requires_ffmpeg
def test_regenerate_metadata_for_clip_with_ollama_double(pipeline, db, sample_video, transcript_path):
    job = db.insert_job(make_job("jobmeta1", sample_video, status="awaiting_review",
                                 transcript_path=str(transcript_path), detected_language="es", analysis_engine="ollama:fake-model"))
    clip = db.insert_clip(Clip(
        id="clipmeta0001", job_id=job.id, idx=0, start=0.2, end=8.0, duration=7.8, title="Título viejo",
        description="Vieja", hook="Viejo", keywords=["viejo"], preview_path="/tmp/vieja.mp4", status="candidate",
    ))
    updated = export_service.regenerate_metadata_for_clip(db, clip.id)
    assert updated.title == "Título regenerado"
    assert updated.description == "Descripción regenerada con #etiqueta"
    assert updated.hook == "Gancho regenerado"
    assert updated.keywords == ["clave", "método"]
    assert updated.preview_path is None  # la vista previa antigua ya no representa el título nuevo
    stored = db.get_clip(clip.id)
    assert stored.title == "Título regenerado"
    assert FakeOllamaClient.instances[-1].closed is True

    # No se regenera un clip ya exportado.
    db.update_clip(clip.id, status="exported", output_path="/tmp/x.mp4")
    with pytest.raises(AutoClipperError, match="ya está exportado"):
        export_service.regenerate_metadata_for_clip(db, clip.id)
    # Clip inexistente.
    with pytest.raises(AutoClipperError, match="ya no existe"):
        export_service.regenerate_metadata_for_clip(db, "no-existe")
    # Modelo no disponible.
    db.update_clip(clip.id, status="candidate", output_path=None)
    FakeOllamaClient.available = False
    with pytest.raises(AutoClipperError, match="No se puede regenerar con Ollama"):
        export_service.regenerate_metadata_for_clip(db, clip.id)
    assert FakeOllamaClient.instances[-1].closed is True


@requires_ffmpeg
def test_regenerate_metadata_for_clip_requires_transcript(pipeline, db, sample_video):
    job = db.insert_job(make_job("jobmeta2", sample_video, status="awaiting_review"))
    clip = db.insert_clip(Clip(id="clipmeta0002", job_id=job.id, idx=0, start=0, end=5, duration=5, title="T"))
    with pytest.raises(AutoClipperError, match="transcripción"):
        export_service.regenerate_metadata_for_clip(db, clip.id)


def test_collect_words_extracts_all_transcript_words():
    transcript = make_transcript(12.0)
    words = collect_words(transcript, 12.0)
    assert len(words) >= 20
    assert all({"start", "end", "word"} <= set(w) for w in words)
    assert all(0.0 <= w["start"] < w["end"] <= 12.0 for w in words)
    assert collect_words({"segments": []}, 12.0) == []
