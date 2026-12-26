"""Generación de subtítulos ASS (incrustados, con palabra activa y keywords) y SRT."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import SUBTITLE_TEMPLATES, SubtitleTemplate
from core.subtitle_utils import format_ass_time, format_srt_time
from core.moment_analyzer import collect_words

logger = logging.getLogger(__name__)
WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
SENTENCE_END = (".", "!", "?", "…", "。", "！", "？")


@dataclass(slots=True)
class TimedWord:
    start: float
    end: float
    text: str
    space_before: bool = True


@dataclass(slots=True)
class CaptionCue:
    start: float
    end: float
    words: list[TimedWord] = field(default_factory=list)


@dataclass
class SubtitleArtifacts:
    ass_path: Path
    srt_path: Path
    cue_count: int
    word_count: int
    output_duration: float
    keywords_used: list[str]


def normalize_keyword_set(keywords: list[str]) -> set[str]:
    result: set[str] = set()
    for keyword in keywords or []:
        for token in WORD_RE.findall(str(keyword).lower()):
            if len(token) >= 2:
                result.add(token)
    return result


def _is_keyword(text: str, keywords: set[str]) -> bool:
    tokens = WORD_RE.findall(text.lower())
    if not tokens:
        return False
    return any(token in keywords for token in tokens)


def _word_text(raw: str, uppercase: bool = False) -> str:
    text = " ".join(str(raw).split())
    text = text.replace("{", "(").replace("}", ")")
    return text.upper() if uppercase else text


def apply_keep_ranges_to_words(
    transcript: dict[str, Any],
    keep_ranges: list[tuple[float, float]],
    video_duration: float,
) -> list[TimedWord]:
    """Mapea palabras globales a la línea de tiempo editada (tras quitar silencios)."""
    all_words = collect_words(transcript, video_duration)
    if not keep_ranges:
        return []
    ranges = sorted((max(0.0, float(a)), float(b)) for a, b in keep_ranges if b > a)
    offsets: list[float] = []
    total = 0.0
    for start, end in ranges:
        offsets.append(total)
        total += end - start
    mapped: list[TimedWord] = []
    for word in all_words:
        ws, we = float(word["start"]), float(word["end"])
        if we <= ranges[0][0] + 0.01 or ws >= ranges[-1][1] - 0.01:
            continue
        for (range_start, range_end), offset in zip(ranges, offsets):
            ov_start = max(ws, range_start)
            ov_end = min(we, range_end)
            if ov_end - ov_start < 0.02:
                continue
            out_start = round(offset + ov_start - range_start, 3)
            out_end = round(offset + ov_end - range_start, 3)
            if out_end - out_start < 0.02:
                continue
            raw = str(word["word"])
            mapped.append(
                TimedWord(
                    start=out_start,
                    end=out_end,
                    text=raw.strip(),
                    space_before=raw[:1].isspace(),
                )
            )
    mapped.sort(key=lambda w: (w.start, w.end))
    # Evitar solapamientos graves entre palabras consecutivas.
    for previous, current in zip(mapped, mapped[1:]):
        if previous.end > current.start and current.start > previous.start:
            previous.end = max(previous.start + 0.02, current.start)
    return [w for w in mapped if w.text]


def build_cues(words: list[TimedWord], template: SubtitleTemplate, max_words: int | None = None) -> list[CaptionCue]:
    """Agrupa palabras en tarjetas cortas, rompiendo por pausas, puntuación y longitud."""
    if not words:
        return []
    words_limit = max(2, min(8, int(max_words or template.max_words)))
    char_limit = max(12, template.max_chars)
    cues: list[CaptionCue] = []
    current: list[TimedWord] = []
    current_chars = 0

    def flush() -> None:
        nonlocal current, current_chars
        if not current:
            return
        start = max(0.0, current[0].start)
        end = max(start + 0.05, current[-1].end)
        cues.append(CaptionCue(start=round(start, 3), end=round(end, 3), words=list(current)))
        current = []
        current_chars = 0

    for word in words:
        text = word.text
        added_chars = len(text) + (1 if current else 0)
        should_break = False
        if current:
            gap = word.start - current[-1].end
            prev_text = current[-1].text
            if len(current) >= words_limit:
                should_break = True
            elif current_chars + added_chars > char_limit:
                should_break = True
            elif gap > 0.75:
                should_break = True
            elif word.start - current[0].start > 3.8:
                should_break = True
            elif prev_text.rstrip().endswith(SENTENCE_END) and len(current) >= 2 and gap > 0.12:
                should_break = True
        if should_break:
            flush()
        current.append(word)
        current_chars += len(text) + (1 if len(current) > 1 else 0)
    flush()

    # Evitar que dos tarjetas se solapen en el tiempo.
    for index in range(len(cues) - 1):
        if cues[index].end > cues[index + 1].start - 0.01:
            cues[index].end = max(cues[index].start + 0.05, cues[index + 1].start - 0.01)
    return cues


def _ass_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", " ")


def _accent_tag(template: SubtitleTemplate) -> str:
    return f"{{\\c&H{template.accent[-6:]}&}}"


def _base_event_text(cue: CaptionCue, template: SubtitleTemplate, keywords: set[str]) -> str:
    parts: list[str] = []
    for index, word in enumerate(cue.words):
        display = _word_text(word.text, template.uppercase)
        prefix = " " if index > 0 and word.space_before else ""
        if keywords and _is_keyword(word.text, keywords) and template.extra_highlight:
            parts.append(f"{prefix}{_accent_tag(template)}{_ass_escape(display)}{{\\r}}")
        else:
            parts.append(f"{prefix}{_ass_escape(display)}")
    return "".join(parts)


def _active_event_text(cue: CaptionCue, template: SubtitleTemplate, active_index: int) -> str:
    """Texto completo de la tarjeta con solo la palabra activa visible (capa superior)."""
    accent6 = template.accent[-6:]
    parts: list[str] = []
    for index, word in enumerate(cue.words):
        display = _ass_escape(_word_text(word.text, template.uppercase))
        prefix = " " if index > 0 and word.space_before else ""
        if index == active_index:
            parts.append(f"{prefix}{{\\alpha&H00&\\c&H{accent6}&}}{display}{{\\alpha&HFF&}}")
        else:
            parts.append(f"{prefix}{{\\alpha&HFF&}}{display}{{\\alpha&HFF&}}")
    return "".join(parts)


def build_ass(cues: list[CaptionCue], template: SubtitleTemplate, keywords: set[str] | None = None) -> str:
    keywords = keywords or set()
    style_format = (
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding"
    )
    style = (
        f"Style: Default,{template.font_name},{template.font_size},{template.primary},{template.secondary},"
        f"{template.outline_colour},{template.back_colour},-1,0,0,0,100,100,{template.letter_spacing},0,"
        f"{template.border_style},{template.outline},{template.shadow},2,{template.margin_h},{template.margin_h},"
        f"{template.margin_v},1"
    )
    events: list[tuple[int, str]] = []
    for cue in cues:
        start = format_ass_time(cue.start)
        end = format_ass_time(cue.end)
        base_text = _base_event_text(cue, template, keywords)
        events.append((
            1,
            f"Dialogue: 1,{start},{end},Default,,0,0,0,,{{\\an2\\pos(540,{1920 - template.margin_v})}}{base_text}",
        ))
        for index, word in enumerate(cue.words):
            w_start = max(cue.start, word.start)
            w_end = min(cue.end, word.end)
            if w_end - w_start < 0.02:
                continue
            active_text = _active_event_text(cue, template, index)
            events.append((
                2,
                f"Dialogue: 2,{format_ass_time(w_start)},{format_ass_time(w_end)},Default,,0,0,0,,"
                f"{{\\an2\\pos(540,{1920 - template.margin_v})}}{active_text}",
            ))
    events.sort(key=lambda item: (item[0], item[1]))
    header = "\n".join([
        "[Script Info]",
        "; Generado por AI AutoClipper",
        "ScriptType: v4.00+",
        "PlayResX: 1080",
        "PlayResY: 1920",
        "ScaledBorderAndShadow: yes",
        "WrapStyle: 2",
        "YCbCr Matrix: TV.709",
        "Collisions: Normal",
        "",
        "[V4+ Styles]",
        style_format,
        style,
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ])
    return header + "\n" + "\n".join(event[1] for event in events) + "\n"


def build_srt(cues: list[CaptionCue]) -> str:
    blocks: list[str] = []
    for index, cue in enumerate(cues, start=1):
        parts: list[str] = []
        for word_index, word in enumerate(cue.words):
            prefix = " " if word_index > 0 and word.space_before else ""
            parts.append(prefix + word.text)
        text = _ass_escape("".join(parts))
        blocks.append(
            f"{index}\n{format_srt_time(cue.start)} --> {format_srt_time(cue.end)}\n{text}\n"
        )
    return "\n".join(blocks)


def generate_subtitles(
    transcript: dict[str, Any],
    *,
    keep_ranges: list[tuple[float, float]],
    video_duration: float,
    keywords: list[str],
    template_key: str = "moderno",
    max_words: int | None = None,
    ass_path: str | Path,
    srt_path: str | Path,
) -> SubtitleArtifacts:
    """Genera los archivos .ass y .srt para un clip en su línea de tiempo final."""
    template = SUBTITLE_TEMPLATES.get(template_key, SUBTITLE_TEMPLATES["moderno"])
    words = apply_keep_ranges_to_words(transcript, keep_ranges, video_duration)
    if not words:
        raise ValueError("No hay palabras transcritas dentro del rango del clip; no se pueden generar subtítulos.")
    keyword_set = normalize_keyword_set(keywords)
    cues = build_cues(words, template, max_words=max_words)
    ass_path = Path(ass_path)
    srt_path = Path(srt_path)
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text(build_ass(cues, template, keyword_set), encoding="utf-8")
    srt_path.write_text(build_srt(cues), encoding="utf-8")
    output_duration = round(sum(max(0.0, b - a) for a, b in keep_ranges), 3)
    used_keywords = sorted(keyword_set)
    return SubtitleArtifacts(
        ass_path=ass_path,
        srt_path=srt_path,
        cue_count=len(cues),
        word_count=len(words),
        output_duration=output_duration,
        keywords_used=used_keywords,
    )
