"""Análisis inteligente de la transcripción con Ollama por tramos."""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ai.clip_ranker import (
    RankOptions,
    SelectedCandidate,
    heuristic_analysis,
    keywords_from_text,
    rank_candidates,
)
from ai.ollama_client import OllamaClient
from ai.prompt_engine import (
    build_analysis_prompts,
    build_chunks,
    build_metadata_prompts,
    build_translation_prompts,
    build_video_title_prompts,
    requested_candidates_for_chunk,
)
from ai.response_validator import (
    ClipMetadataResponse,
    RawClipResponse,
    SubtitleTranslationResponse,
    VideoTitleResponse,
    valid_candidates_from_response,
)
from config import Preset, get_preset
from core.errors import AnalysisError, JobCancelled, OllamaConnectionError, OllamaError, OllamaValidationError
from core.utils import clamp, format_seconds

logger = logging.getLogger(__name__)


@dataclass
class AnalysisOutcome:
    candidates: list[SelectedCandidate]
    engine: str
    diagnostics: dict[str, Any] = field(default_factory=dict)
    chunk_errors: list[str] = field(default_factory=list)


def collect_words(transcript: dict[str, Any], video_duration: float) -> list[dict[str, Any]]:
    """Devuelve palabras con timestamps absolutos y saneados, listas para subtítulos."""
    words: list[dict[str, Any]] = []
    for segment in transcript.get("segments", []) or []:
        segment_start = max(0.0, float(segment.get("start", 0.0)))
        segment_end = min(video_duration, float(segment.get("end", segment_start)))
        raw_words = segment.get("words") or []
        segment_words: list[dict[str, Any]] = []
        for raw in raw_words:
            text = str(raw.get("word") or raw.get("text") or "")
            if not text.strip():
                continue
            try:
                start = float(raw.get("start", segment_start))
                end = float(raw.get("end", start))
            except (TypeError, ValueError):
                continue
            start = clamp(start, 0.0, video_duration)
            end = clamp(end, start, video_duration)
            if end <= start:
                end = min(video_duration, start + 0.02)
            if end <= start:
                continue
            segment_words.append({
                "start": round(start, 3),
                "end": round(end, 3),
                "word": text,
                "probability": float(raw.get("probability", 1.0) or 0.0),
            })
        if not segment_words:
            # Respaldo: repartir el texto del segmento uniformemente si Whisper no dio palabras.
            tokens = segment.get("text", "").split()
            span = max(0.05, segment_end - segment_start)
            if tokens and span > 0:
                step = span / len(tokens)
                for index, token in enumerate(tokens):
                    segment_words.append({
                        "start": round(segment_start + index * step, 3),
                        "end": round(min(segment_end, segment_start + (index + 1) * step), 3),
                        "word": token,
                        "probability": 0.5,
                    })
        words.extend(segment_words)
    words.sort(key=lambda item: (item["start"], item["end"]))
    return words


def _transcript_text_for_range(words: list[dict[str, Any]], start: float, end: float) -> str:
    selected = [w for w in words if w["end"] > start + 0.02 and w["start"] < end - 0.02]
    raw = "".join(str(w["word"]) for w in selected)
    return " ".join(raw.split())


class MomentAnalyzer:
    def __init__(self, ollama: OllamaClient, *, allow_fallback: bool = False):
        self.ollama = ollama
        self.allow_fallback = allow_fallback

    def analyze(
        self,
        transcript: dict[str, Any],
        *,
        preset: Preset,
        video_duration: float,
        min_duration: float,
        max_duration: float,
        clip_count: int,
        scene_cuts: list[float] | None = None,
        audio_language: str = "auto",
        video_title: str = "",
        metadata_language: str = "es",
        progress_cb: Callable[[float, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> AnalysisOutcome:
        def report(fraction: float, message: str) -> None:
            if progress_cb:
                progress_cb(clamp(fraction, 0.0, 1.0), message)

        def check_cancel() -> None:
            if cancel_check and cancel_check():
                raise JobCancelled("Trabajo cancelado por el usuario")

        segments = transcript.get("segments", []) or []
        chunks = build_chunks(segments)
        if not chunks:
            raise AnalysisError("La transcripción está vacía: no hay contenido analizable.")
        words = collect_words(transcript, video_duration)
        options = RankOptions(
            video_duration=video_duration,
            min_duration=min_duration,
            max_duration=max_duration,
            clip_count=clip_count,
            preset=preset,
            segments=segments,
            scene_cuts=list(scene_cuts or []),
            words=words,
        )

        logger.info(
            "Análisis IA: %d tramo(s), preset=%s, clips=%d, duración=%.1fs",
            len(chunks), preset.key, clip_count, video_duration,
        )
        report(0.02, f"Analizando transcripción con {self.ollama.model} ({len(chunks)} tramo(s))…")

        all_candidates = []
        chunk_errors: list[str] = []
        chunk_diagnostics: list[dict[str, Any]] = []
        source_offset = 0

        for chunk in chunks:
            check_cancel()
            requested = requested_candidates_for_chunk(chunk, clip_count, video_duration)
            system_prompt, user_prompt = build_analysis_prompts(
                chunk,
                preset=preset,
                video_duration=video_duration,
                min_duration=min_duration,
                max_duration=max_duration,
                clip_count=clip_count,
                requested=requested,
                audio_language=audio_language,
                video_title=video_title,
                metadata_language=metadata_language,
            )

            def validator(response: RawClipResponse, chunk=chunk) -> RawClipResponse:
                if not response.clips:
                    # El prompt autoriza {"clips": []} cuando un tramo no aporta buenos momentos;
                    # aceptarlo evita gastar 3 reintentos innecesarios por tramo vacío.
                    return response
                valid, notes = valid_candidates_from_response(response, video_duration, min_seconds=4.0)
                inside = []
                for candidate in valid:
                    midpoint = (candidate.start + candidate.end) / 2
                    if candidate.start < chunk.end + 5 and candidate.end > chunk.start - 5 and chunk.start - 10 <= midpoint <= chunk.end + 10:
                        inside.append(candidate)
                    else:
                        notes.append(
                            f"clip {candidate.start:.1f}-{candidate.end:.1f}s fuera del tramo {chunk.start:.1f}-{chunk.end:.1f}s"
                        )
                if not inside:
                    detail = "; ".join(notes[:3]) or "sin candidatos"
                    raise ValueError(f"no hay candidatos válidos dentro del tramo ({detail})")
                return RawClipResponse(clips=inside)

            try:
                response, _raw = self.ollama.generate_json(
                    system_prompt,
                    user_prompt,
                    RawClipResponse,
                    post_validator=validator,
                    extra_instructions=f"El tramo analizado va de {chunk.start:.1f} a {chunk.end:.1f} segundos.",
                    cancel_check=cancel_check,
                    context_label=f"análisis tramo {chunk.index}/{chunk.total}",
                )
                chunk_diagnostics.append({"chunk": chunk.index, "returned": len(response.clips)})
                all_candidates.extend(response.clips)
                source_offset += len(response.clips)
            except OllamaConnectionError:
                raise
            except OllamaValidationError as exc:
                message = f"Tramo {chunk.index}/{chunk.total}: {exc}"
                logger.warning(message)
                chunk_errors.append(message)
                chunk_diagnostics.append({"chunk": chunk.index, "returned": 0, "error": str(exc)})
            except OllamaError as exc:
                message = f"Tramo {chunk.index}/{chunk.total}: {exc}"
                logger.warning(message)
                chunk_errors.append(message)
                chunk_diagnostics.append({"chunk": chunk.index, "returned": 0, "error": str(exc)})
            report(chunk.index / len(chunks) * 0.9, f"Tramo {chunk.index}/{len(chunks)} analizado ({len(all_candidates)} candidato(s)).")

        diagnostics: dict[str, Any] = {
            "chunks": len(chunks),
            "chunk_details": chunk_diagnostics,
            "chunk_errors": chunk_errors,
            "model": self.ollama.model,
            "preset": preset.key,
        }

        if not all_candidates:
            if self.allow_fallback:
                logger.warning("Sin candidatos de Ollama; usando fallback heurístico habilitado explícitamente.")
                selected, heuristic_diag = heuristic_analysis(segments, options, source_offset=source_offset)
                diagnostics.update(heuristic_diag)
                diagnostics["fallback_reason"] = "; ".join(chunk_errors)[:500] or "Ollama no devolvió candidatos"
                report(1.0, "Selección heurística de emergencia completada.")
                return AnalysisOutcome(selected, "heuristic_fallback", diagnostics, chunk_errors)
            detail = chunk_errors[-1] if chunk_errors else "el modelo no devolvió candidatos"
            raise AnalysisError(
                "Ollama no devolvió ningún momento válido. "
                f"Detalle: {detail[:400]}. Puedes reintentar, cambiar de modelo o activar el modo heurístico de "
                "emergencia en Configuración."
            )

        report(0.92, f"Evaluando {len(all_candidates)} candidato(s) y eliminando duplicados…")
        selected, ranking_diag = rank_candidates(all_candidates, options)
        diagnostics.update(ranking_diag)
        if not selected:
            if self.allow_fallback:
                logger.warning("Ranking sin clips suficientes; usando fallback heurístico habilitado.")
                selected, heuristic_diag = heuristic_analysis(segments, options, source_offset=source_offset)
                diagnostics.update(heuristic_diag)
                diagnostics["fallback_reason"] = "los candidatos de Ollama no superaron el umbral de calidad"
                report(1.0, "Selección heurística de emergencia completada.")
                return AnalysisOutcome(selected, "heuristic_fallback", diagnostics, chunk_errors)
            raise AnalysisError(
                "Ollama respondió, pero ningún candidato superó el umbral de calidad ni pudo ajustarse a frases "
                "completas dentro de la duración permitida. Prueba aumentar la duración máxima o cambiar de modelo."
            )

        message = f"{len(selected)} clip(s) seleccionado(s) de {len(all_candidates)} candidato(s)."
        if chunk_errors:
            message += f" {len(chunk_errors)} tramo(s) requirieron atención."
        report(1.0, message)
        return AnalysisOutcome(selected, f"ollama:{self.ollama.model}", diagnostics, chunk_errors)


def _sample_transcript_excerpt(transcript: dict[str, Any], max_chars: int = 2600) -> str:
    """Toma el inicio y muestras repartidas del video para resumir el tema general."""
    segments = [
        " ".join(str(s.get("text") or "").split())
        for s in (transcript.get("segments") or [])
        if str(s.get("text") or "").strip()
    ]
    if not segments:
        return ""
    opening = segments[:18]
    chosen: list[str] = list(opening)
    remaining = segments[18:]
    if remaining:
        step = max(1, len(remaining) // 16)
        chosen.extend(remaining[::step][:16])
    parts: list[str] = []
    total = 0
    for line in chosen:
        if total + len(line) + 1 > max_chars:
            break
        parts.append(line)
        total += len(line) + 1
    return "\n".join(parts)


def generate_video_title(
    ollama: OllamaClient,
    *,
    transcript: dict[str, Any],
    video_duration: float,
    audio_language: str,
    filename: str = "",
    metadata_language: str = "es",
    cancel_check: Callable[[], bool] | None = None,
) -> str:
    excerpt = _sample_transcript_excerpt(transcript)
    if not excerpt:
        return ""
    system_prompt, user_prompt = build_video_title_prompts(
        excerpt=excerpt,
        video_duration=video_duration,
        audio_language=audio_language,
        filename=filename,
        metadata_language=metadata_language,
    )
    response, _ = ollama.generate_json(
        system_prompt,
        user_prompt,
        VideoTitleResponse,
        cancel_check=cancel_check,
        context_label="título del video original",
    )
    return response.title.strip().rstrip(".")


def regenerate_clip_metadata(
    ollama: OllamaClient,
    *,
    transcript: dict[str, Any],
    clip_start: float,
    clip_end: float,
    current_title: str,
    preset_key: str,
    audio_language: str,
    video_duration: float,
    video_title: str = "",
    metadata_language: str = "es",
) -> ClipMetadataResponse:
    words = collect_words(transcript, video_duration)
    fragment = _transcript_text_for_range(words, clip_start, clip_end)
    if not fragment.strip():
        raise AnalysisError("No hay texto transcrito dentro de este clip para regenerar los metadatos.")
    preset = get_preset(preset_key)
    system_prompt, user_prompt = build_metadata_prompts(
        transcript_text=fragment,
        current_title=current_title,
        preset=preset,
        duration=clip_end - clip_start,
        audio_language=audio_language,
        video_title=video_title,
        metadata_language=metadata_language,
    )
    response, _ = ollama.generate_json(
        system_prompt,
        user_prompt,
        ClipMetadataResponse,
        context_label="regenerar metadatos",
    )
    return response


def translate_clip_segments(
    ollama: OllamaClient,
    *,
    segments: list[tuple[str, str]],
    target_language: str,
) -> dict[str, str]:
    if not segments:
        raise AnalysisError("No hay segmentos de subtítulos dentro de este clip para traducir.")
    system_prompt, user_prompt = build_translation_prompts(
        segments=segments,
        target_language=target_language,
    )
    response, _ = ollama.generate_json(
        system_prompt,
        user_prompt,
        SubtitleTranslationResponse,
        context_label="traducir subtítulos",
    )
    valid_ids = {seg_id for seg_id, _ in segments}
    translated = {item.id: item.text for item in response.segments if item.id in valid_ids and item.text}
    if not translated:
        raise AnalysisError("Ollama no devolvió segmentos traducidos válidos.")
    return translated
