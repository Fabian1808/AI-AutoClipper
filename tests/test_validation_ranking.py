"""Pruebas de validación Pydantic, cliente Ollama (con transporte simulado), ranking y fallback."""
from __future__ import annotations

import json

import httpx
import pytest
from pydantic import ValidationError

from ai.clip_ranker import RankOptions, heuristic_analysis, rank_candidates, snap_and_fit
from ai.ollama_client import OllamaClient
from ai.response_validator import (
    CandidateScores,
    RawCandidate,
    RawClipResponse,
    parse_json_object,
    valid_candidates_from_response,
    validate_analysis_text,
    validate_metadata_text,
    validation_error_summary,
)
from config import PRESETS, get_preset
from core.errors import AnalysisError, JobCancelled, OllamaConnectionError, OllamaError, OllamaValidationError
from core.moment_analyzer import MomentAnalyzer, collect_words

from conftest import make_transcript

FULL_SCORES = {"interes": 8, "claridad": 8, "coherencia": 8, "contexto": 8, "retencion": 8, "inicio": 8, "cierre": 8}


def raw_candidate(start=0, end=20, title="Título", scores=None, keywords=None) -> RawCandidate:
    return RawCandidate(
        start=start, end=end, title=title, description="Desc", summary="Resumen", category="explicacion",
        keywords=keywords or ["clave"], scores=CandidateScores(**(scores or FULL_SCORES)),
    )


# ------------------------------------------------------------ JSON + Pydantic
def test_parse_json_object_accepts_markdown_and_prose():
    fenced = 'Aquí tienes:\n```json\n{"clips": []}\n```\nListo.'
    assert parse_json_object(fenced) == {"clips": []}
    prose = 'Respuesta: {"clips": [{"start": 1}]} fin'
    assert parse_json_object(prose) == {"clips": [{"start": 1}]}


# Nota: la última cadena se escribe con comillas dobles escapadas porque
# Python 3.14.4 tiene un fallo de tokenizador con esa combinación exacta de
# comillas dentro de un decorador (verificado al escribir estas pruebas).
@pytest.mark.parametrize("bad", ["", "   ", "sin json", "[1, 2, 3]", "{\"clips\": [}"])
def test_parse_json_object_rejects_invalid(bad: str):
    with pytest.raises(ValueError):
        parse_json_object(bad)


def test_scores_coercion_and_defaults():
    scores = CandidateScores(interes="8,5", claridad=85, coherencia=150, contexto="4", retencion=0, inicio=9.999, cierre="nota 7")
    assert scores.interes == 8.5
    assert scores.claridad == 8.5
    assert scores.coherencia == 10.0
    assert scores.contexto == 4.0
    assert scores.retencion == 0.0
    assert scores.inicio == 10.0
    assert scores.cierre == 7.0
    with pytest.raises(ValidationError):
        CandidateScores(**{**FULL_SCORES, "interes": "sin número"})
    with pytest.raises(ValidationError):
        CandidateScores(**{k: v for k, v in FULL_SCORES.items() if k != "cierre"})


def test_candidate_coerces_timestamps_strings_and_rejects_inverted():
    c = RawCandidate(
        start="00:05", end="75,5", title='  "Un   título"  ', hook="  gancho  ", description="x" * 650,
        keywords="#clave, otra; tercera", category="Pregunta", scores=FULL_SCORES,
    )
    assert c.start == 5.0 and c.end == 75.5
    assert c.title == "Un título"
    assert c.description == "x" * 500  # se recorta a 500 tras aceptar hasta 700
    assert c.keywords == ["clave", "otra", "tercera"]
    assert c.category == "pregunta_respuesta"
    with pytest.raises(ValidationError):  # más de 700 caracteres se rechaza y se pide corregir
        RawCandidate(start=0, end=10, title="X", description="x" * 1200, scores=FULL_SCORES)
    with pytest.raises(ValidationError, match="termina antes de empezar"):
        RawCandidate(start=20, end=10, title="X", scores=FULL_SCORES)
    with pytest.raises(ValidationError):
        RawCandidate(start=0, end=10, title="   ", scores=FULL_SCORES)
    with pytest.raises(ValidationError):
        raw_candidate(0, 10, scores={**FULL_SCORES, "interes": "NaN"})


def test_valid_candidates_filters_and_clamps_to_real_duration():
    response = RawClipResponse(clips=[
        raw_candidate(5, 20, "válido"),
        raw_candidate(-3, 12, "inicio negativo"),
        raw_candidate(45, 60, "fin excedido"),
        raw_candidate(12, 13, "demasiado corto"),
        raw_candidate(52, 60, "fuera del video"),
    ])
    valid, notes = valid_candidates_from_response(response, video_duration=50.0, min_seconds=4.0)
    titles = [c.title for c in valid]
    assert titles == ["válido", "inicio negativo", "fin excedido"]
    assert valid[1].start == 0.0 and valid[1].end == 12.0
    assert valid[2].start == 45.0 and valid[2].end == 50.0  # se recorta, no se inventa
    assert all(0.0 <= c.start < c.end <= 50.0 for c in valid)
    assert any("fuera de la duración real" in n for n in notes)
    assert any("duración insuficiente" in n for n in notes)
    assert any("límites ajustados" in n for n in notes)


def test_validate_analysis_text_accepts_aliases_and_metadata():
    text = '{"candidates": [{"start": 1, "end": 12, "title": "Hola", "scores": ' + json.dumps(FULL_SCORES) + "}]}"
    parsed = validate_analysis_text(text)
    assert [c.title for c in parsed.clips] == ["Hola"]
    assert validate_analysis_text('{"result": []}').clips == []
    meta = validate_metadata_text('{"title": "  Título limpio ", "description": "Desc", "hook": "Hook", "keywords": "#uno, dos"}')
    assert meta.title == "Título limpio"
    assert meta.keywords == ["uno", "dos"]
    with pytest.raises(ValidationError):
        validate_metadata_text('{"title": ""}')


def test_validation_error_summary_is_readable():
    try:
        RawCandidate(start=0, end=0, title="x", scores=FULL_SCORES)
    except ValidationError as exc:
        summary = validation_error_summary(exc)
    assert "termina antes de empezar" in summary
    assert validation_error_summary(ValueError("fallo directo")) == "fallo directo"


# ---------------------------------------------------------------- Ollama client
def _chat_response(content: str, status: int = 200) -> httpx.Response:
    if status != 200:
        return httpx.Response(status, json={"error": content})
    return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})


def test_ollama_client_retries_with_feedback_and_returns_valid_json():
    calls: list[dict] = []
    responses = [
        _chat_response("esto no es json"),
        _chat_response('{"clips": [{"start": 0, "end": 20, "title": "Bien", "scores": ' + json.dumps(FULL_SCORES) + "}]}"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return responses[len(calls) - 1]

    client = OllamaClient("http://fake-ollama:11434", "modelo-prueba", max_retries=2, transport=httpx.MockTransport(handler))
    try:
        result, raw = client.generate_json("sistema", "usuario", RawClipResponse, context_label="test")
    finally:
        client.close()
    assert len(calls) == 2
    assert result.clips[0].title == "Bien"
    assert "Bien" in raw  # `raw` es la respuesta válida del último intento
    # La segunda petición incluye la respuesta errónea y feedback de corrección.
    second_messages = calls[1]["messages"]
    assert second_messages[2]["role"] == "assistant" and second_messages[2]["content"] == "esto no es json"
    assert second_messages[3]["role"] == "user" and "no pasó la validación" in second_messages[3]["content"]
    assert calls[0]["stream"] is False
    assert calls[0]["model"] == "modelo-prueba"
    assert calls[0]["options"]["temperature"] == 0.2
    # El primer intento usa JSON Schema; no debe ser el literal "json".
    assert isinstance(calls[0]["format"], dict)


def test_ollama_client_raises_after_exhausting_retries():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return _chat_response('{"clips": "no es lista"}')

    client = OllamaClient("http://fake-ollama:11434", "m", max_retries=1, transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(OllamaValidationError) as exc:
            client.generate_json("s", "u", RawClipResponse, context_label="test")
    finally:
        client.close()
    assert len(calls) == 2
    assert exc.value.attempts == 2


def test_ollama_client_post_validator_feedback_and_cancel():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return _chat_response('{"clips": [{"start": 0, "end": 20, "title": "X", "scores": ' + json.dumps(FULL_SCORES) + "}]}")

    def reject(response: RawClipResponse) -> RawClipResponse:
        raise ValueError("fuera del tramo permitido")

    client = OllamaClient("http://fake-ollama:11434", "m", max_retries=1, transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(OllamaValidationError, match="fuera del tramo"):
            client.generate_json("s", "u", RawClipResponse, post_validator=reject, extra_instructions="Tramo 1-20s")
        assert len(calls) == 2
        with pytest.raises(JobCancelled):
            client.generate_json("s", "u", RawClipResponse, cancel_check=lambda: True)
    finally:
        client.close()


def test_ollama_client_connection_and_http_errors():
    def connect_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = OllamaClient("http://fake:11434", "m", max_retries=0, transport=httpx.MockTransport(connect_error))
    try:
        with pytest.raises(OllamaConnectionError, match="No se pudo conectar con Ollama"):
            client.generate_json("s", "u", RawClipResponse)
        with pytest.raises(OllamaConnectionError):
            client.list_model_names()
    finally:
        client.close()

    def not_found(request: httpx.Request) -> httpx.Response:
        return _chat_response("model 'm' not found", status=404)

    client = OllamaClient("http://fake:11434", "m", max_retries=0, transport=httpx.MockTransport(not_found))
    try:
        with pytest.raises(OllamaError, match="no encuentra el modelo"):
            client.generate_json("s", "u", RawClipResponse)
    finally:
        client.close()


def test_ollama_client_falls_back_to_plain_json_format_when_schema_rejected():
    formats: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        formats.append(payload["format"])
        if isinstance(payload["format"], dict):
            return _chat_response("invalid format schema", status=400)
        return _chat_response('{"clips": []}')

    client = OllamaClient("http://fake:11434", "m", max_retries=0, transport=httpx.MockTransport(handler))
    try:
        result, _ = client.generate_json("s", "u", RawClipResponse)
    finally:
        client.close()
    assert result.clips == []
    assert len(formats) == 2 and isinstance(formats[0], dict) and formats[1] == "json"


def test_ollama_client_model_listing_and_availability():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5-coder:7b-32k"}, {"name": "llama3:8b"}]})
        return httpx.Response(404)

    client = OllamaClient("http://fake:11434", "qwen2.5-coder:7b-32k", transport=httpx.MockTransport(handler))
    try:
        assert client.list_model_names() == ["llama3:8b", "qwen2.5-coder:7b-32k"]
        assert client.check_model_available()[0] is True
    finally:
        client.close()
    missing = OllamaClient("http://fake:11434", "no-existe", transport=httpx.MockTransport(handler))
    try:
        available, message = missing.check_model_available()
        assert available is False and "no está instalado" in message
    finally:
        missing.close()


# --------------------------------------------------------------- ranking real
def _segments_40s() -> list[dict]:
    topics = [
        "La clave para aprender rápido es practicar todos los días con intención.",
        "Muchas personas creen que necesitan un talento especial para estudiar.",
        "El primer paso es dividir el tema en bloques pequeños y claros.",
        "La segunda idea es espaciar la práctica a lo largo de la semana.",
        "Explicar en voz alta lo aprendido revela los huecos en el conocimiento.",
        "El descanso y el sueño consolidan la memoria después de estudiar.",
        "Los exámenes de práctica muestran el progreso real con honestidad.",
        "Un error corregido a tiempo vale más que diez repasos pasivos.",
        "La constancia vence al talento cuando el método es el adecuado.",
        "En resumen, practicar con foco y repasar te transforma por completo.",
    ]
    return [
        {"start": float(i * 4), "end": float(i * 4 + 4), "text": text}
        for i, text in enumerate(topics)
    ]


def _options(preset_key="general", clip_count=2, words=None, min_d=10.0, max_d=20.0, duration=40.0) -> RankOptions:
    preset = PRESETS[preset_key]
    return RankOptions(
        video_duration=duration, min_duration=min_d, max_duration=max_d, clip_count=clip_count,
        preset=preset, segments=_segments_40s(), scene_cuts=[8.0, 16.0, 24.0, 32.0], words=words or [],
    )


def test_rank_snaps_to_complete_segments_and_respects_limits():
    options = _options()
    candidates = [
        raw_candidate(2.7, 13.1, "Corto"),
        raw_candidate(0.5, 39.5, "Demasiado largo"),
        raw_candidate(16.2, 30.9, "Medio"),
    ]
    selected, diag = rank_candidates(candidates, options)
    assert selected, diag
    assert diag["received"] == 3
    assert len(selected) <= 2
    for clip in selected:
        assert 10.0 - 1e-6 <= clip.duration <= 20.0 + 1e-6
        assert clip.start in {0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0}
        assert clip.end in {4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0}
        assert 0.0 <= clip.start < clip.end <= 40.0
        assert isinstance(clip.composite_score, float) and 0.0 <= clip.composite_score <= 10.0
        assert set(clip.scores) == set(FULL_SCORES)


def test_snap_and_fit_expands_short_candidate_and_rejects_disjoint():
    options = _options()
    # Un candidato que no solapa ningún segmento no puede ajustarse sin inventar contenido.
    assert snap_and_fit(raw_candidate(45, 60), options) is None
    # Un candidato demasiado corto se extiende a frases completas hasta el mínimo configurado.
    fit = snap_and_fit(raw_candidate(0, 1), options)
    assert fit is not None
    start, end, first, last = fit
    assert start == 0.0 and last > first
    assert 10.0 - 1e-6 <= end - start <= 20.0 + 1e-6


def test_presets_change_ranking_order_for_same_candidates():
    retencion_alta = {**FULL_SCORES, "interes": 9, "retencion": 10, "inicio": 9, "cierre": 9, "claridad": 6, "coherencia": 6, "contexto": 6}
    claridad_alta = {**FULL_SCORES, "claridad": 10, "coherencia": 10, "contexto": 10, "retencion": 6, "inicio": 6, "cierre": 6, "interes": 6}
    candidates = [
        raw_candidate(0, 20, "Retención", scores=retencion_alta),      # segmentos 0-4 aprox
        raw_candidate(20, 40, "Claridad", scores=claridad_alta),      # segmentos 5-9
    ]
    viral, _ = rank_candidates(candidates, _options("viral", clip_count=2))
    educativo, _ = rank_candidates(candidates, _options("educativo", clip_count=2))
    assert len(viral) == 2 and len(educativo) == 2
    assert viral[0].title == "Retención"
    assert educativo[0].title == "Claridad"
    assert viral[0].composite_score > viral[1].composite_score
    assert educativo[0].composite_score > educativo[1].composite_score
    # Los mismos candidatos se puntúan distinto según los pesos del preset.
    v = next(c for c in viral if c.title == "Retención").composite_score
    e = next(c for c in educativo if c.title == "Retención").composite_score
    assert v > e


def test_ranking_deduplicates_overlapping_and_similar_candidates():
    candidates = [
        raw_candidate(0, 20, "A", scores={**FULL_SCORES, "interes": 9}),
        raw_candidate(0.2, 19.8, "A copia", scores={**FULL_SCORES, "interes": 9}),
        raw_candidate(0.5, 20.0, "A copia 2", scores={**FULL_SCORES, "interes": 9}),
        raw_candidate(20, 40, "B", scores={**FULL_SCORES, "interes": 7}),
    ]
    selected, diag = rank_candidates(candidates, _options(clip_count=4))
    assert diag["deduplicated"] >= 2
    titles = [c.title for c in selected]
    assert "B" in titles
    assert len(selected) <= 2


def test_ranking_filters_by_score_but_keeps_best_low_quality_candidate():
    low = {k: 2.2 for k in FULL_SCORES}
    selected, diag = rank_candidates([raw_candidate(0, 20, "Malo", scores=low)], _options())
    assert selected == []
    assert diag["rejected"] == []
    # Si es el único y supera 4.0 (aunque no el umbral), se conserva como último recurso.
    medium = {k: 4.8 for k in FULL_SCORES}
    selected2, _ = rank_candidates([raw_candidate(0, 20, "Regular", scores=medium)], _options("viral"))
    # viral min_score 6.0 -> se relaja a 5.25; 4.8 sigue por debajo, pero el último recurso >= 4.0 lo conserva.
    assert [c.title for c in selected2] == ["Regular"]


def test_ranking_keywords_use_preset_highlights_and_words():
    transcript = make_transcript(duration=40.0)
    words = collect_words(transcript, 40.0)
    segments = transcript["segments"]
    options = RankOptions(
        video_duration=40.0, min_duration=4.0, max_duration=14.0, clip_count=1,
        preset=get_preset("educativo"), segments=segments, scene_cuts=[], words=words,
    )
    candidate = raw_candidate(0.0, 12.0, "Clase", keywords=["clave", "inventada", "estudiar"])
    selected, _ = rank_candidates([candidate], options)
    assert selected
    assert "clave" in selected[0].keywords
    # Una keyword que no aparece ni en el clip ni en el preset no debe colarse.
    assert "inventada" not in selected[0].keywords


def test_heuristic_fallback_returns_labeled_candidates():
    transcript = make_transcript(duration=40.0)
    options = RankOptions(
        video_duration=40.0, min_duration=5.0, max_duration=16.0, clip_count=2,
        preset=get_preset("general"), segments=transcript["segments"], scene_cuts=[],
        words=collect_words(transcript, 40.0),
    )
    selected, diag = heuristic_analysis(transcript["segments"], options)
    assert 1 <= len(selected) <= 2
    assert diag["heuristic_candidates"] >= 1
    for clip in selected:
        assert 5.0 <= clip.duration <= 16.0
        assert clip.title
        assert clip.scores


# -------------------------------------------------------------- MomentAnalyzer
class _FakeOllama:
    def __init__(self, handler):
        self.model = "fake-model"
        self._handler = handler
        self.calls = 0

    def generate_json(self, system_prompt, user_prompt, response_model, **kwargs):
        self.calls += 1
        return self._handler(system_prompt, user_prompt, kwargs)


def test_moment_analyzer_with_valid_ai_response_uses_ollama_engine():
    transcript = make_transcript(duration=40.0)
    candidate = {
        "start": 4.0, "end": 20.0, "title": "Práctica con intención",
        "description": "Desc", "hook": "Gancho", "summary": "Resumen", "category": "consejo",
        "keywords": ["clave", "práctica"], "scores": FULL_SCORES,
    }

    def handler(system_prompt, user_prompt, kwargs):
        assert "JSON" in system_prompt
        assert "clave" in user_prompt or "aprender" in user_prompt
        validator = kwargs.get("post_validator")
        response = RawClipResponse(clips=[RawCandidate(**candidate)])
        if validator:
            response = validator(response)
        return response, "{}"

    fake = _FakeOllama(handler)
    analyzer = MomentAnalyzer(fake, allow_fallback=False)
    progress: list[tuple[float, str]] = []
    outcome = analyzer.analyze(
        transcript, preset=get_preset("educativo"), video_duration=40.0, min_duration=10.0,
        max_duration=25.0, clip_count=1, scene_cuts=[4.0, 20.0], progress_cb=lambda f, m: progress.append((f, m)),
    )
    assert fake.calls == 1
    assert outcome.engine == "ollama:fake-model"
    assert len(outcome.candidates) == 1
    clip = outcome.candidates[0]
    assert clip.title == "Práctica con intención"
    assert 10.0 <= clip.duration <= 25.0
    assert clip.start >= 0.0 and clip.end <= 40.0
    assert outcome.diagnostics["received"] == 1
    assert progress and progress[-1][0] == 1.0


def test_moment_analyzer_without_fallback_raises_on_invalid_ai_output():
    transcript = make_transcript(duration=40.0)

    def handler(system_prompt, user_prompt, kwargs):
        validator = kwargs.get("post_validator")
        response = RawClipResponse(clips=[])
        # Igual que el cliente real: un fallo del post-validador agota los reintentos.
        try:
            if validator:
                response = validator(response)
        except ValueError as exc:
            raise OllamaValidationError(str(exc), attempts=3, last_response="{}") from exc
        return response, "{}"

    analyzer = MomentAnalyzer(_FakeOllama(handler), allow_fallback=False)
    with pytest.raises(AnalysisError, match="no devolvió ningún momento válido"):
        analyzer.analyze(
            transcript, preset=get_preset("general"), video_duration=40.0, min_duration=10.0,
            max_duration=20.0, clip_count=2,
        )


def test_moment_analyzer_fallback_is_explicit_and_never_silent():
    transcript = make_transcript(duration=40.0)

    def handler(system_prompt, user_prompt, kwargs):
        raise OllamaValidationError("respuesta inválida de prueba", attempts=3, last_response="")

    analyzer = MomentAnalyzer(_FakeOllama(handler), allow_fallback=True)
    outcome = analyzer.analyze(
        transcript, preset=get_preset("general"), video_duration=40.0, min_duration=8.0,
        max_duration=18.0, clip_count=2,
    )
    assert outcome.engine == "heuristic_fallback"
    assert outcome.candidates
    assert "fallback_reason" in outcome.diagnostics
    assert outcome.chunk_errors


def test_moment_analyzer_connection_error_never_falls_back():
    transcript = make_transcript(duration=40.0)

    def handler(system_prompt, user_prompt, kwargs):
        raise OllamaConnectionError("Ollama caído")

    analyzer = MomentAnalyzer(_FakeOllama(handler), allow_fallback=True)
    with pytest.raises(OllamaConnectionError):
        analyzer.analyze(
            transcript, preset=get_preset("general"), video_duration=40.0, min_duration=8.0,
            max_duration=18.0, clip_count=2,
        )


def test_moment_analyzer_cancel_raises_job_cancelled():
    transcript = make_transcript(duration=40.0)
    analyzer = MomentAnalyzer(_FakeOllama(lambda *a, **k: (_ for _ in ()).throw(AssertionError("no debe llamarse"))))
    with pytest.raises(JobCancelled):
        analyzer.analyze(
            transcript, preset=get_preset("general"), video_duration=40.0, min_duration=8.0,
            max_duration=18.0, clip_count=1, cancel_check=lambda: True,
        )


def test_moment_analyzer_rejects_candidates_outside_chunk_with_feedback():
    """El validador por tramo debe rechazar timestamps inventados lejos del tramo."""
    transcript = make_transcript(duration=40.0)
    calls = {"n": 0}

    def handler(system_prompt, user_prompt, kwargs):
        calls["n"] += 1
        validator = kwargs.get("post_validator")
        far_away = RawClipResponse(clips=[raw_candidate(0.0, 10.0, "Lejano")])
        try:
            if validator:
                validator(far_away)
        except ValueError as exc:
            raise OllamaValidationError(str(exc), attempts=3, last_response="")
        raise AssertionError("El validador debió rechazar un clip fuera del tramo")

    fake = _FakeOllama(handler)
    analyzer = MomentAnalyzer(fake, allow_fallback=False)
    # Habla densa que empieza en t=20 s y dura 150 s: se trocea en varios tramos, todos posteriores
    # a 0-10 s, así que el candidato "lejano" debe ser rechazado en cada tramo con feedback.
    dense_segments = [
        {"start": float(20 + t * 5), "end": float(20 + t * 5 + 4.8), "text": " ".join(["aprender"] * 40)}
        for t in range(30)
    ]
    dense_transcript = {"segments": dense_segments}
    with pytest.raises(AnalysisError):
        analyzer.analyze(
            dense_transcript, preset=get_preset("general"), video_duration=170.0, min_duration=10.0,
            max_duration=20.0, clip_count=1,
        )
    assert calls["n"] >= 2  # varios tramos, todos rechazaron el clip inventado


def test_build_chunks_splits_long_transcript_with_bounds_and_overlap():
    from ai.prompt_engine import build_chunks

    segments = [
        {"start": float(t * 5), "end": float(t * 5 + 4.8), "text": " ".join(["aprender"] * 40)}
        for t in range(30)
    ]
    chunks = build_chunks(segments)
    assert len(chunks) >= 2
    assert [c.index for c in chunks] == list(range(1, len(chunks) + 1))
    assert all(c.total == len(chunks) for c in chunks)
    for c in chunks:
        assert 0.0 <= c.start < c.end <= 150.1
        assert c.segment_count >= 1
        assert c.text.startswith("[")
    # Cada tramo incluye la última línea del anterior como solapamiento de contexto.
    assert chunks[1].start < chunks[0].end
    assert build_chunks([]) == []
