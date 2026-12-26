"""Ranking, ajuste a límites reales, deduplicación y fallback heurístico explícito."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from ai.response_validator import RawCandidate, RawClipResponse
from config import PRESETS, STOPWORDS_ES, Preset
from core.utils import clamp

WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
HASHTAG_SUFFIXES = "#Shorts #Viral #Video"


class SelectedCandidate(BaseModel):
    start: float
    end: float
    duration: float
    title: str
    description: str = ""
    hook: str = ""
    summary: str = ""
    category: str = "otro"
    keywords: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    composite_score: float = 0.0
    source_index: int = 0
    adjusted_start: float = 0.0
    adjusted_end: float = 0.0


@dataclass(slots=True)
class RankOptions:
    video_duration: float
    min_duration: float
    max_duration: float
    clip_count: int
    preset: Preset
    segments: list[dict[str, Any]]
    scene_cuts: list[float] = field(default_factory=list)
    words: list[dict[str, Any]] = field(default_factory=list)


def normalize_token(token: str) -> str:
    return (token or "").strip().lower()


def keywords_from_text(text: str) -> list[str]:
    return [m.group(0).lower() for m in WORD_RE.finditer(text or "")]


def _segment_lines(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for segment in segments:
        text = " ".join(str(segment.get("text") or "").split())
        if not text:
            continue
        try:
            start = max(0.0, float(segment.get("start", 0.0)))
            end = float(segment.get("end", start))
        except (TypeError, ValueError):
            continue
        if end - start < 0.05:
            end = start + 0.05
        lines.append({"start": round(start, 3), "end": round(end, 3), "text": text})
    lines.sort(key=lambda item: item["start"])
    return lines


def _compute_bounds(
    lines: list[dict[str, Any]], first: int, last: int, preset: Preset, video_duration: float
) -> tuple[float, float]:
    speech_start = lines[first]["start"]
    speech_end = lines[last]["end"]
    prev_end = lines[first - 1]["end"] if first > 0 else 0.0
    next_start = lines[last + 1]["start"] if last + 1 < len(lines) else video_duration
    lead = min(max(0.0, preset.lead_in), max(0.0, speech_start - prev_end))
    tail = min(max(0.0, preset.tail_out), max(0.0, next_start - speech_end))
    return round(max(0.0, speech_start - lead), 3), round(min(video_duration, speech_end + tail), 3)


def snap_and_fit(
    candidate: RawCandidate, options: RankOptions
) -> tuple[float, float, int, int] | None:
    """Ajusta un candidato a frases completas y a la duración configurada.

    Devuelve (inicio, fin, primer_segmento, último_segmento) o None si no es
    posible construir un clip válido sin inventar contenido.
    """
    lines = _segment_lines(options.segments)
    if not lines:
        return None
    preset = options.preset
    min_dur, max_dur = options.min_duration, options.max_duration
    if max_dur < min_dur:
        min_dur, max_dur = max_dur, min_dur
    target = clamp(float(preset.target_duration), min_dur, max_dur)
    ideal_min = clamp(float(preset.ideal_min), min_dur, max_dur)

    overlapping = [
        i for i, line in enumerate(lines)
        if line["end"] > candidate.start + 0.05 and line["start"] < candidate.end - 0.05
    ]
    if not overlapping:
        return None
    first_idx, last_idx = overlapping[0], overlapping[-1]
    # Evitar incluir un segmento que apenas roza el candidato (menos de 0.15 s).
    while first_idx < last_idx:
        overlap = min(lines[first_idx]["end"], candidate.end) - max(lines[first_idx]["start"], candidate.start)
        if overlap >= 0.15:
            break
        first_idx += 1
    while last_idx > first_idx:
        overlap = min(lines[last_idx]["end"], candidate.end) - max(lines[last_idx]["start"], candidate.start)
        if overlap >= 0.15:
            break
        last_idx -= 1

    def duration(i: int, j: int) -> float:
        start, end = _compute_bounds(lines, i, j, preset, options.video_duration)
        return end - start

    i, j = first_idx, last_idx
    current = duration(i, j)

    if current > max_dur:
        # Elegir la ventana contigua de frases (dentro del candidato) más cercana al objetivo.
        best: tuple[float, int, int] | None = None
        for start_i in range(first_idx, last_idx + 1):
            for end_j in range(start_i, last_idx + 1):
                value = duration(start_i, end_j)
                if value > max_dur + 1e-6:
                    break
                if value + 1e-6 < min_dur:
                    continue
                cost = abs(value - target)
                if best is None or cost < best[0] - 1e-9:
                    best = (cost, start_i, end_j)
        if best is None:
            return None
        _, i, j = best
        current = duration(i, j)

    # Extender si quedó por debajo del mínimo o si es claramente más corto que lo ideal.
    extra_added = 0
    while True:
        current = duration(i, j)
        desired = ideal_min if current >= min_dur else min_dur
        if current >= desired - 1e-6:
            break
        if current >= min_dur and extra_added >= 2:
            break
        candidates_to_add: list[tuple[float, int, int]] = []
        if j + 1 < len(lines):
            value = duration(i, j + 1)
            if value <= max_dur + 1e-6:
                candidates_to_add.append((abs(value - target), i, j + 1))
        if i > 0:
            value = duration(i - 1, j)
            if value <= max_dur + 1e-6:
                candidates_to_add.append((abs(value - target), i - 1, j))
        if not candidates_to_add:
            break
        candidates_to_add.sort(key=lambda item: (item[0], item[1]))
        _, i, j = candidates_to_add[0]
        extra_added += 1

    start, end = _compute_bounds(lines, i, j, preset, options.video_duration)
    final_duration = end - start
    if final_duration < min_dur - 1e-6 or final_duration > max_dur + 1e-6:
        return None
    if final_duration > options.video_duration + 1e-6:
        return None
    return round(start, 3), round(end, 3), i, j


def _clean_keywords(
    raw_keywords: list[str],
    clip_words: list[dict[str, Any]],
    preset: Preset,
    lines: list[dict[str, Any]],
    first: int,
    last: int,
) -> list[str]:
    spoken_tokens: set[str] = set()
    for word in clip_words:
        spoken_tokens.update(keywords_from_text(str(word.get("word") or "")))
    clip_text = " ".join(lines[k]["text"] for k in range(first, last + 1)).lower()

    result: list[str] = []

    def add(token: str) -> None:
        token = normalize_token(token).strip("#.,;:!?¡¿\"'()[]{}")
        if not token:
            return
        parts = keywords_from_text(token)
        for part in parts if len(parts) > 1 else [token]:
            if len(part) < 3 and part not in {"ia", "tv", "ok", "no"}:
                continue
            if part in STOPWORDS_ES:
                continue
            if spoken_tokens and part not in spoken_tokens and part not in clip_text:
                continue
            if part not in result:
                result.append(part)

    for keyword in raw_keywords:
        add(keyword)
    # Palabras de énfasis del preset que realmente se pronuncian en el clip.
    for keyword in preset.extra_highlights:
        for part in keywords_from_text(keyword):
            if part in spoken_tokens and len(part) >= 3 and part not in STOPWORDS_ES:
                add(part)
    # Relleno determinista con palabras largas del fragmento si aún hay pocas.
    if len(result) < 3:
        frequencies: dict[str, int] = {}
        for token in spoken_tokens:
            if len(token) >= 5 and token not in STOPWORDS_ES:
                frequencies[token] = sum(1 for w in clip_words if token in keywords_from_text(str(w.get("word") or "")))
        for token, _ in sorted(frequencies.items(), key=lambda item: (-item[1], -len(item[0]), item[0])):
            if token not in result:
                result.append(token)
            if len(result) >= 6:
                break
    return result[:10]


def _clip_text(lines: list[dict[str, Any]], first: int, last: int) -> str:
    return " ".join(lines[k]["text"] for k in range(first, last + 1))


def _tokens_for_dedupe(text: str) -> set[str]:
    return {
        token for token in keywords_from_text(text)
        if len(token) >= 4 and token not in STOPWORDS_ES
    }


def _scene_aligned(start: float, end: float, scene_cuts: list[float]) -> bool:
    return any(abs(cut - start) <= 1.0 or abs(cut - end) <= 1.0 for cut in scene_cuts)


def rank_candidates(
    candidates: list[RawCandidate], options: RankOptions, *, source_offset: int = 0
) -> tuple[list[SelectedCandidate], dict[str, Any]]:
    """Ajusta, puntúa, deduplica y selecciona candidatos.

    Devuelve (seleccionados, diagnóstico). Los candidatos fuera de duración o
    sin frases completas se descartan; nunca se generan timestamps nuevos.
    """
    lines = _segment_lines(options.segments)
    weights = options.preset.weights.normalized().model_dump()
    scene_cuts = sorted(c for c in options.scene_cuts if math.isfinite(c))
    diagnostics: dict[str, Any] = {"received": len(candidates), "rejected": [], "deduplicated": 0}

    prepared: list[SelectedCandidate] = []
    for index, candidate in enumerate(candidates):
        fitted = snap_and_fit(candidate, options)
        if fitted is None:
            diagnostics["rejected"].append({"index": index + source_offset, "reason": "duración o frases no ajustables"})
            continue
        start, end, first, last = fitted
        duration = end - start
        scores = {name: float(value) for name, value in candidate.scores.model_dump().items()}
        composite = sum(weights.get(name, 0.0) * scores.get(name, 5.0) for name in weights)
        # Ajuste suave por encaje en la duración ideal y alineación con escenas.
        target = clamp(float(options.preset.target_duration), options.min_duration, options.max_duration)
        ideal_min = clamp(float(options.preset.ideal_min), options.min_duration, options.max_duration)
        ideal_max = clamp(float(options.preset.ideal_max), options.min_duration, options.max_duration)
        penalty = 0.0
        if duration < ideal_min:
            penalty += min(0.6, (ideal_min - duration) / max(ideal_min, 1.0) * 1.2)
        elif duration > ideal_max:
            penalty += min(0.6, (duration - ideal_max) / max(ideal_max, 1.0) * 1.2)
        if duration < target:
            penalty += min(0.25, (target - duration) / max(target, 1.0) * 0.4)
        bonus = 0.12 if _scene_aligned(start, end, scene_cuts) else 0.0
        composite = round(clamp(composite - penalty + bonus, 0.0, 10.0), 2)

        clip_words = [
            w for w in options.words
            if w["end"] > start + 1e-4 and w["start"] < end - 1e-4
        ]
        text = _clip_text(lines, first, last)
        keywords = _clean_keywords(candidate.keywords, clip_words, options.preset, lines, first, last)
        prepared.append(
            SelectedCandidate(
                start=start,
                end=end,
                duration=round(duration, 3),
                title=candidate.title.strip()[:100] or "Momento destacado",
                description=candidate.description.strip(),
                hook=candidate.hook.strip(),
                summary=candidate.summary.strip() or text[:240],
                category=candidate.category,
                keywords=keywords,
                scores=scores,
                composite_score=composite,
                source_index=index + source_offset,
                adjusted_start=round(candidate.start, 3),
                adjusted_end=round(candidate.end, 3),
            )
        )

    prepared.sort(key=lambda c: (-c.composite_score, c.start))
    unique: list[SelectedCandidate] = []
    for candidate in prepared:
        duplicate = False
        cand_tokens = _tokens_for_dedupe(
            _clip_text(lines, *_line_range(lines, candidate.start, candidate.end))
        ) if lines else set()
        for kept in unique:
            overlap = max(0.0, min(candidate.end, kept.end) - max(candidate.start, kept.start))
            if overlap <= 0:
                continue
            union = max(candidate.end, kept.end) - min(candidate.start, kept.start)
            min_dur = max(0.01, min(candidate.duration, kept.duration))
            if union > 0 and overlap / union > 0.28:
                duplicate = True
                break
            if overlap / min_dur > 0.42:
                duplicate = True
                break
            kept_tokens = _tokens_for_dedupe(
                _clip_text(lines, *_line_range(lines, kept.start, kept.end))
            ) if lines else set()
            if len(cand_tokens) >= 4 and len(kept_tokens) >= 4:
                jaccard = len(cand_tokens & kept_tokens) / len(cand_tokens | kept_tokens)
                if jaccard > 0.55:
                    duplicate = True
                    break
        if duplicate:
            diagnostics["deduplicated"] += 1
        else:
            unique.append(candidate)

    threshold = float(options.preset.min_score)
    eligible = [c for c in unique if c.composite_score >= threshold]
    if len(eligible) < options.clip_count:
        relaxed_threshold = max(4.5, threshold - 0.75)
        eligible = [c for c in unique if c.composite_score >= relaxed_threshold]
    if not eligible and unique and unique[0].composite_score >= 4.0:
        eligible = [unique[0]]
    selected = eligible[: options.clip_count]
    diagnostics["unique"] = len(unique)
    diagnostics["eligible"] = len(eligible)
    diagnostics["selected"] = len(selected)
    return selected, diagnostics


def _line_range(lines: list[dict[str, Any]], start: float, end: float) -> tuple[int, int]:
    indices = [
        i for i, line in enumerate(lines)
        if line["end"] > start + 0.05 and line["start"] < end - 0.05
    ]
    if not indices:
        return 0, max(0, len(lines) - 1)
    return indices[0], indices[-1]


# --------------------------------------------------------------------- heuristic fallback
def _title_from_text(text: str, fallback: str = "Momento destacado") -> str:
    clean = " ".join(text.split()).strip(" -–—:;,.")
    if not clean:
        return fallback
    # Primera frase razonablemente corta.
    sentence = re.split(r"(?<=[.!?…])\s+", clean)[0].strip()
    if len(sentence) < 12:
        sentence = clean
    if len(sentence) > 72:
        sentence = sentence[:69].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return sentence[0].upper() + sentence[1:] if sentence else fallback


def heuristic_candidates(segments: list[dict[str, Any]], options: RankOptions) -> list[RawCandidate]:
    """Selección local de emergencia SIN IA. Solo se usa si el usuario la habilita.

    No pretende sustituir al modelo: prioriza ventanas completas, densidad de
    palabras clave del preset, puntuación y equilibrio de duración.
    """
    lines = _segment_lines(segments)
    if not lines:
        return []
    preset = options.preset
    min_dur, max_dur = options.min_duration, options.max_duration
    target = clamp(float(preset.target_duration), min_dur, max_dur)
    ideal_min = clamp(float(preset.ideal_min), min_dur, max_dur)
    highlights = [part for phrase in preset.extra_highlights for part in keywords_from_text(phrase)]
    candidates: list[tuple[float, RawCandidate]] = []
    for i in range(len(lines)):
        start, _ = _compute_bounds(lines, i, i, preset, options.video_duration)
        j = i
        while j + 1 < len(lines):
            _, candidate_end = _compute_bounds(lines, i, j + 1, preset, options.video_duration)
            if candidate_end - start > max_dur:
                break
            j += 1
        _, end = _compute_bounds(lines, i, j, preset, options.video_duration)
        duration = end - start
        if duration < min_dur or duration > max_dur:
            continue
        text = " ".join(lines[k]["text"] for k in range(i, j + 1))
        tokens = keywords_from_text(text)
        token_set = set(tokens)
        hits = sum(1 for token in tokens if token in highlights)
        unique_content = {t for t in token_set if len(t) >= 4 and t not in STOPWORDS_ES}
        has_question = "?" in text or "¿" in text
        first_text = lines[i]["text"]
        start_bonus = 1.0 if ("?" in first_text or "!" in first_text or re.match(r"^(imagina|mira|escucha|la clave|el secreto|nunca|si |cuando |lo que)", first_text.lower())) else 0.0
        density = len(unique_content) / max(1.0, len(tokens) / 100.0)
        length_fit = 1.0 - min(1.0, abs(duration - target) / max(target, 1.0))
        base = 4.7 + 0.35 * min(4, hits) + 0.8 * length_fit + 0.35 * start_bonus + (0.25 if has_question else 0.0)
        base += 0.25 if density > 45 else 0.0
        base = round(clamp(base, 3.5, 8.2), 2)
        raw_score = base
        scores = {
            "interes": round(clamp(raw_score + 0.2 * min(3, hits), 0, 10), 2),
            "claridad": round(clamp(raw_score, 0, 10), 2),
            "coherencia": round(clamp(raw_score + 0.2, 0, 10), 2),
            "contexto": round(clamp(raw_score + 0.1, 0, 10), 2),
            "retencion": round(clamp(raw_score + 0.3 * min(3, hits) + 0.3 * start_bonus, 0, 10), 2),
            "inicio": round(clamp(raw_score + 0.4 * start_bonus - 0.3 * (1 - length_fit), 0, 10), 2),
            "cierre": round(clamp(raw_score + (0.3 if text.rstrip().endswith((".", "!", "?", "…")) else -0.2), 0, 10), 2),
        }
        category = "pregunta_respuesta" if has_question else ("consejo" if hits else "otro")
        keywords = [t for t in highlights if t in token_set and t not in STOPWORDS_ES]
        for token in sorted(unique_content, key=lambda t: (-tokens.count(t), -len(t), t)):
            if token not in keywords:
                keywords.append(token)
            if len(keywords) >= 6:
                break
        candidate = RawCandidate(
            start=round(start, 3),
            end=round(end, 3),
            title=_title_from_text(first_text),
            hook="",
            description=f"{_title_from_text(text)} {HASHTAG_SUFFIXES}".strip()[:500],
            summary=text[:240],
            category=category,
            keywords=keywords,
            scores=scores,
        )
        candidates.append((raw_score, candidate))
    candidates.sort(key=lambda item: -item[0])
    return [candidate for _, candidate in candidates[: max(6, options.clip_count * 3)]]


def heuristic_analysis(segments: list[dict[str, Any]], options: RankOptions, *, source_offset: int = 0) -> tuple[list[SelectedCandidate], dict[str, Any]]:
    candidates = heuristic_candidates(segments, options)
    selected, diagnostics = rank_candidates(candidates, options, source_offset=source_offset)
    diagnostics["heuristic_candidates"] = len(candidates)
    return selected, diagnostics
