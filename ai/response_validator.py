"""Esquemas Pydantic y validación de las respuestas JSON de Ollama."""
from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

SCORE_FIELDS = ("interes", "claridad", "coherencia", "contexto", "retencion", "inicio", "cierre")
ALLOWED_CATEGORIES = {
    "historia", "consejo", "opinion", "pregunta_respuesta", "explicacion", "sorpresa",
    "reflexion", "educativo", "humor", "otro",
}
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _coerce_score(value: Any) -> float:
    if value is None:
        raise ValueError("puntuación ausente")
    if isinstance(value, str):
        value = value.strip().replace(",", ".")
        match = re.search(r"-?\d+(?:\.\d+)?", value)
        if not match:
            raise ValueError(f"puntuación no numérica: {value!r}")
        value = float(match.group(0))
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"puntuación no numérica: {value!r}") from exc
    number = float(value)
    if number != number:  # NaN
        raise ValueError("puntuación NaN")
    if 10 < number <= 100:
        number /= 10.0
    return round(max(0.0, min(10.0, number)), 2)


class CandidateScores(BaseModel):
    """Puntuaciones 0-10 solicitadas al modelo."""

    model_config = ConfigDict(extra="ignore")

    interes: float
    claridad: float
    coherencia: float
    contexto: float
    retencion: float
    inicio: float
    cierre: float

    @field_validator(*SCORE_FIELDS, mode="before")
    @classmethod
    def _validate_score(cls, value: Any) -> float:
        return _coerce_score(value)


class RawCandidate(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    start: float
    end: float
    title: str = Field(min_length=1, max_length=180)
    hook: str = Field(default="", max_length=300)
    description: str = Field(default="", max_length=700)
    summary: str = Field(default="", max_length=700)
    category: str = Field(default="otro", max_length=40)
    keywords: list[str] = Field(default_factory=list)
    scores: CandidateScores

    @field_validator("start", "end", mode="before")
    @classmethod
    def _coerce_time(cls, value: Any) -> float:
        if isinstance(value, str):
            value = value.strip().replace(",", ".")
            if ":" in value:
                parts = [float(p) for p in value.split(":")]
                total = 0.0
                for part in parts:
                    total = total * 60 + part
                value = total
            else:
                value = float(value)
        number = float(value)
        if number != number:
            raise ValueError("timestamp NaN")
        return number

    @field_validator("keywords", mode="before")
    @classmethod
    def _coerce_keywords(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            value = re.split(r"[,;|]", value)
        if not isinstance(value, (list, tuple, set)):
            return []
        result: list[str] = []
        for item in value:
            token = str(item).strip().strip("#").strip()
            if token and len(token) <= 60:
                result.append(token)
            if len(result) >= 12:
                break
        return result

    @field_validator("category", mode="before")
    @classmethod
    def _coerce_category(cls, value: Any) -> str:
        raw = str(value or "otro").strip().lower().replace(" ", "_").replace("-", "_")
        if raw in {"pregunta", "respuesta", "q&a", "qa", "preguntas_y_respuestas"}:
            raw = "pregunta_respuesta"
        if raw in {"divertido", "comedia", "humoristico"}:
            raw = "humor"
        if raw in {"educación", "educacion"}:
            raw = "educativo"
        return raw if raw in ALLOWED_CATEGORIES else "otro"

    @model_validator(mode="after")
    def _basic_times(self) -> "RawCandidate":
        if self.end <= self.start:
            raise ValueError(f"el clip termina antes de empezar ({self.start} -> {self.end})")
        self.title = " ".join(self.title.replace('"', "").split())[:100]
        if not self.title:
            raise ValueError("título vacío")
        self.hook = " ".join(self.hook.split())[:240]
        self.description = " ".join(self.description.split())[:500]
        self.summary = " ".join(self.summary.split())[:500]
        return self


class RawClipResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    clips: list[RawCandidate] = Field(default_factory=list, max_length=30)


class ClipMetadataResponse(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=180)
    description: str = Field(default="", max_length=700)
    hook: str = Field(default="", max_length=300)
    keywords: list[str] = Field(default_factory=list)

    @field_validator("keywords", mode="before")
    @classmethod
    def _coerce_keywords(cls, value: Any) -> list[str]:
        return RawCandidate._coerce_keywords(value)

    @model_validator(mode="after")
    def _clean(self) -> "ClipMetadataResponse":
        self.title = " ".join(self.title.replace('"', "").split())[:100]
        if not self.title:
            raise ValueError("título vacío")
        self.description = " ".join(self.description.split())[:500]
        self.hook = " ".join(self.hook.split())[:240]
        return self


class VideoTitleResponse(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    title: str = Field(min_length=1, max_length=180)

    @model_validator(mode="after")
    def _clean(self) -> "VideoTitleResponse":
        self.title = " ".join(self.title.replace('"', "").split())[:80]
        if not self.title:
            raise ValueError("título vacío")
        return self


class TranslatedSegment(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    id: str = Field(min_length=1, max_length=24)
    text: str = Field(min_length=0, max_length=600)

    @field_validator("id", mode="before")
    @classmethod
    def _coerce_id(cls, value: Any) -> str:
        return str(value).strip()


class SubtitleTranslationResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    segments: list[TranslatedSegment] = Field(default_factory=list)


def parse_json_object(text: str) -> dict[str, Any]:
    """Extrae un objeto JSON aunque el modelo lo envuelva en texto o bloques Markdown."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("respuesta vacía del modelo")
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("la respuesta no contiene un objeto JSON")
        try:
            parsed = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSON inválido: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("se esperaba un objeto JSON en la raíz")
    return parsed


def valid_candidates_from_response(
    response: RawClipResponse, video_duration: float, *, min_seconds: float = 4.0
) -> tuple[list[RawCandidate], list[str]]:
    """Recorta timestamps límite dentro del video y descarta candidatos inválidos.

    Los clips que empiezan después del final o que no tienen duración útil se
    descartan (nunca se inventan tiempos). Los extremos ligeramente fuera del
    rango se ajustan a [0, duración] para no superar nunca el video original.
    """
    valid: list[RawCandidate] = []
    notes: list[str] = []
    for index, candidate in enumerate(response.clips, start=1):
        start = candidate.start
        end = candidate.end
        if start >= video_duration - 0.5 or end <= 0.5:
            notes.append(f"clip {index}: fuera de la duración real ({start:.1f}-{end:.1f}s)")
            continue
        clamped_start = max(0.0, min(start, video_duration))
        clamped_end = max(0.0, min(end, video_duration))
        if clamped_end - clamped_start < min_seconds:
            notes.append(f"clip {index}: duración insuficiente tras ajustar ({clamped_end - clamped_start:.1f}s)")
            continue
        if clamped_start != start or clamped_end != end:
            notes.append(f"clip {index}: límites ajustados a la duración real del video")
        updated = candidate.model_copy(update={"start": clamped_start, "end": clamped_end})
        valid.append(updated)
    return valid, notes


def validate_analysis_text(text: str) -> RawClipResponse:
    parsed = parse_json_object(text)
    if "clips" not in parsed and "candidates" in parsed:
        parsed["clips"] = parsed.pop("candidates")
    if "clips" not in parsed and isinstance(parsed.get("result"), list):
        parsed["clips"] = parsed["result"]
    return RawClipResponse.model_validate(parsed)


def validate_metadata_text(text: str) -> ClipMetadataResponse:
    parsed = parse_json_object(text)
    return ClipMetadataResponse.model_validate(parsed)


def validation_error_summary(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts = []
        for error in exc.errors()[:6]:
            location = ".".join(str(p) for p in error.get("loc", [])) or "raíz"
            parts.append(f"{location}: {error.get('msg')}")
        return "; ".join(parts) or str(exc)
    return str(exc)


def keyword_tokens(text: str) -> list[str]:
    return [match.group(0).lower() for match in _WORD_RE.finditer(text or "")]
