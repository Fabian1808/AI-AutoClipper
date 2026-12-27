"""Generación de subtítulos ASS (incrustados, con palabra activa y keywords) y SRT."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import SUBTITLE_TEMPLATES, TITLE_COLORS, SubtitleTemplate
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


def apply_subtitle_overrides(
    transcript: dict[str, Any], overrides: dict[str, str] | None
) -> dict[str, Any]:
    """Devuelve una copia ligera de la transcripción aplicando correcciones manuales por segmento."""
    if not overrides:
        return transcript
    clean_overrides = {str(k).strip(): str(v) for k, v in overrides.items()}
    new_segments: list[dict[str, Any]] = []
    changed = False
    for index, segment in enumerate(transcript.get("segments", []) or []):
        seg_id = str(segment.get("id", index))
        if seg_id not in clean_overrides:
            new_segments.append(segment)
            continue
        changed = True
        edited = " ".join(clean_overrides[seg_id].split()).strip()
        seg_copy = dict(segment)
        seg_copy["text"] = edited
        if not edited:
            seg_copy["words"] = []
            new_segments.append(seg_copy)
            continue
        tokens = edited.split()
        raw_words = list(segment.get("words") or [])
        if raw_words and len(tokens) == len(raw_words):
            updated_words = []
            for tok_idx, (tok, raw_w) in enumerate(zip(tokens, raw_words)):
                w_copy = dict(raw_w)
                w_copy["word"] = (" " if tok_idx > 0 else "") + tok
                updated_words.append(w_copy)
            seg_copy["words"] = updated_words
        else:
            seg_start = max(0.0, float(segment.get("start", 0.0)))
            seg_end = max(seg_start + 0.05, float(segment.get("end", seg_start + 0.05)))
            step = (seg_end - seg_start) / max(1, len(tokens))
            seg_copy["words"] = [
                {
                    "start": round(seg_start + i * step, 3),
                    "end": round(min(seg_end, seg_start + (i + 1) * step), 3),
                    "word": (" " if i > 0 else "") + tok,
                    "probability": 1.0,
                }
                for i, tok in enumerate(tokens)
            ]
        new_segments.append(seg_copy)
    if not changed:
        return transcript
    copy = dict(transcript)
    copy["segments"] = new_segments
    return copy


def clip_segments_for_editor(
    transcript: dict[str, Any],
    start: float,
    end: float,
    overrides: dict[str, str] | None = None,
) -> list[tuple[str, str]]:
    """Lista pares (segment_id, texto) que solapan el rango [start, end] del clip."""
    effective = apply_subtitle_overrides(transcript, overrides)
    result: list[tuple[str, str]] = []
    for index, segment in enumerate(effective.get("segments", []) or []):
        try:
            s_start = float(segment.get("start", 0.0))
            s_end = float(segment.get("end", s_start))
        except (TypeError, ValueError):
            continue
        if s_end <= start + 0.02 or s_start >= end - 0.02:
            continue
        seg_id = str(segment.get("id", index))
        text = " ".join(str(segment.get("text") or "").split())
        if text or (overrides and seg_id in overrides):
            result.append((seg_id, text))
    return result


def format_clip_subtitles_for_editor(
    transcript: dict[str, Any],
    start: float,
    end: float,
    overrides: dict[str, str] | None = None,
) -> str:
    pairs = clip_segments_for_editor(transcript, start, end, overrides)
    return "\n".join(f"{seg_id} | {text}" for seg_id, text in pairs)


def parse_editor_subtitles(raw_text: str) -> dict[str, str]:
    """Convierte líneas 'ID | texto' en un diccionario de reemplazos por segmento."""
    overrides: dict[str, str] = {}
    for line in (raw_text or "").splitlines():
        stripped = line.strip()
        if not stripped or "|" not in stripped:
            continue
        seg_id, text = stripped.split("|", 1)
        clean_id = seg_id.strip()
        if not clean_id:
            continue
        overrides[clean_id] = " ".join(text.split()).strip()
    return overrides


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
    # En estilos con caja (BorderStyle=3), ocultar el borde/caja en la capa activa
    # evita que el fondo semitransparente se oscurezca doblemente bajo la palabra activa.
    box_override = "\\3a&HFF&\\4a&HFF&" if template.border_style == 3 else ""
    parts: list[str] = []
    for index, word in enumerate(cue.words):
        display = _ass_escape(_word_text(word.text, template.uppercase))
        prefix = " " if index > 0 and word.space_before else ""
        if index == active_index:
            parts.append(f"{prefix}{{\\alpha&H00&{box_override}\\c&H{accent6}&}}{display}{{\\alpha&HFF&{box_override}}}")
        else:
            parts.append(f"{prefix}{{\\alpha&HFF&{box_override}}}{display}{{\\alpha&HFF&{box_override}}}")
    return "".join(parts)


def wrap_title_lines(text: str, *, max_chars: int = 24, max_lines: int = 3) -> list[str]:
    """Divide un título en líneas equilibradas para centrarlo sobre el video vertical."""
    clean = " ".join((text or "").replace("\n", " ").split()).strip()
    if not clean:
        return []
    words = clean.split()
    if len(clean) <= max_chars or len(words) == 1:
        return [clean]
    # Probar cuántas líneas hacen falta (2 o 3) repartiendo de forma equilibrada.
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        if current and len(candidate) > max_chars:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    # Si se pasó de max_lines, compactar en la última línea con elipsis si es muy larga.
    if len(lines) > max_lines:
        kept = lines[: max_lines - 1]
        tail = " ".join(lines[max_lines - 1 :])
        if len(tail) > max_chars + 4:
            tail = tail[: max_chars + 1].rsplit(" ", 1)[0].rstrip(",;:-") + "…"
        kept.append(tail)
        lines = kept
    # Equilibrar 2 líneas cuando la segunda quedó muy corta (ej. una sola palabra).
    if len(lines) == 2 and len(words) >= 3:
        best_split = None
        best_diff = abs(len(lines[0]) - len(lines[1]))
        for idx in range(1, len(words)):
            left = " ".join(words[:idx])
            right = " ".join(words[idx:])
            if len(left) <= max_chars + 3 and len(right) <= max_chars + 3:
                diff = abs(len(left) - len(right))
                if diff < best_diff:
                    best_diff = diff
                    best_split = [left, right]
        if best_split is not None:
            lines = best_split
    return lines


def resolve_overlay_title(video_title: str, clip_title: str, title_source: str = "video") -> tuple[str, str]:
    """Determina (título principal, subtítulo opcional) para incrustar en el video."""
    v = " ".join((video_title or "").split()).strip()
    c = " ".join((clip_title or "").split()).strip()
    mode = (title_source or "video").lower()
    if mode == "clip":
        return (c or v, "")
    if mode == "both":
        if v and c and v.lower() != c.lower():
            return (v, c)
        return (v or c, "")
    # "video" por defecto: prioriza el título del video original grande.
    return (v or c, "")


def compute_title_y(
    framing_used: str, source_width: int, source_height: int, title_position: str = "auto"
) -> int:
    """Calcula la coordenada Y (base 1920) para centrar el título en zona segura."""
    pos = (title_position or "auto").lower()
    if pos == "alto":
        return 210
    if pos == "bajo":
        if framing_used == "blur" and source_width > 0 and source_height > 0:
            fg_h = min(1920, int(round(1080 * source_height / source_width)))
            fg_top = (1920 - fg_h) / 2.0
            if fg_top >= 260:
                return max(260, int(fg_top - 120))
        return 360
    if framing_used == "blur" and source_width > 0 and source_height > 0:
        fg_h = min(1920, int(round(1080 * source_height / source_width)))
        fg_top = (1920 - fg_h) / 2.0
        if fg_top >= 260:
            # Centrado en la banda superior desenfocada, dejando aire bajo la barra de estado y sobre el video.
            target = int(round(fg_top * 0.60))
            return max(220, min(target, int(fg_top - 110)))
    # Encuadre a pantalla completa (rostro, centro, vertical): zona segura superior.
    return 250


def ass_color_to_rgb_hex(ass_color: str) -> str:
    """Convierte '&HAABBGGRR' o '&H00BBGGRR' a '#RRGGBB' para filtros FFmpeg."""
    raw = (ass_color or "&H0066D1FF").replace("&H", "").replace("&", "").strip()
    if len(raw) >= 6:
        bgr = raw[-6:]
        bb, gg, rr = bgr[0:2], bgr[2:4], bgr[4:6]
        return f"0x{rr}{gg}{bb}"
    return "0xFFD166"


def _title_font_size(lines: list[str]) -> int:
    longest = max((len(line) for line in lines), default=0)
    if len(lines) >= 3 or longest > 26:
        return 50
    if len(lines) == 2 or longest > 20:
        return 56
    return 62


def _build_title_styles_and_events(
    *,
    title_text: str,
    title_subtitle: str,
    title_y: int,
    duration: float,
    template: SubtitleTemplate,
    title_color: str = "blanco",
    title_fade: bool = True,
) -> tuple[list[str], list[tuple[int, str]]]:
    clean_title = " ".join((title_text or "").split()).strip()
    if not clean_title:
        return [], []
    use_uppercase = template.uppercase
    display_title = clean_title.upper() if use_uppercase else clean_title
    wrap_chars = 21 if use_uppercase else 25
    lines = wrap_title_lines(display_title, max_chars=wrap_chars, max_lines=3)
    if not lines:
        return [], []
    font_size = _title_font_size(lines)
    primary_col = TITLE_COLORS.get((title_color or "blanco").lower(), TITLE_COLORS["blanco"])[1]
    t_border_style = 3
    if template.border_style == 3:
        t_outline_col = template.outline_colour if template.outline_colour != "&H00000000" else "&HA8000000"
        t_outline = 18
    else:
        t_outline_col = "&HB0000000"
        t_outline = 16
    t_shadow = 0
    title_style = (
        f"Style: Title,{template.font_name},{font_size},{primary_col},{primary_col},"
        f"{t_outline_col},{template.back_colour},-1,0,0,0,100,100,0.4,0,"
        f"{t_border_style},{t_outline},{t_shadow},5,70,70,80,1"
    )
    styles = [title_style]
    escaped_title = r"\N".join(_ass_escape(line) for line in lines)
    end_ts = format_ass_time(max(0.5, duration))
    fade_tag = r"\fad(320,240)" if title_fade else ""
    events: list[tuple[int, str]] = [
        (3, f"Dialogue: 3,0:00:00.00,{end_ts},Title,,0,0,0,,{{\\an5\\pos(540,{int(title_y)}){fade_tag}}}{escaped_title}")
    ]
    clean_sub = " ".join((title_subtitle or "").split()).strip()
    if clean_sub:
        accent6 = template.accent[-6:]
        sub_lines = wrap_title_lines(clean_sub, max_chars=30, max_lines=2)
        sub_size = 38
        sub_style = (
            f"Style: TitleSub,{template.font_name},{sub_size},&H00{accent6}&,&H00{accent6}&,"
            f"&H00000000,&H80000000,-1,0,0,0,100,100,0.2,0,1,4,2,5,70,70,80,1"
        )
        styles.append(sub_style)
        title_block_h = len(lines) * (font_size + 14) + 28
        sub_y = int(title_y + title_block_h / 2 + len(sub_lines) * (sub_size + 6) / 2)
        escaped_sub = r"\N".join(_ass_escape(line) for line in sub_lines)
        events.append(
            (3, f"Dialogue: 3,0:00:00.00,{end_ts},TitleSub,,0,0,0,,{{\\an5\\pos(540,{sub_y}){fade_tag}}}{escaped_sub}")
        )
    return styles, events


def build_ass(
    cues: list[CaptionCue],
    template: SubtitleTemplate,
    keywords: set[str] | None = None,
    *,
    title_text: str = "",
    title_subtitle: str = "",
    title_y: int = 360,
    title_color: str = "blanco",
    title_fade: bool = True,
    output_duration: float | None = None,
) -> str:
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
    extra_styles: list[str] = []
    events: list[tuple[int, str]] = []
    duration_for_title = output_duration if output_duration is not None else max((c.end for c in cues), default=0.0)
    if title_text:
        title_styles, title_events = _build_title_styles_and_events(
            title_text=title_text,
            title_subtitle=title_subtitle,
            title_y=title_y,
            duration=duration_for_title,
            template=template,
            title_color=title_color,
            title_fade=title_fade,
        )
        extra_styles.extend(title_styles)
        events.extend(title_events)
    cue_fade = r"\fad(60,40)" if title_fade else ""
    for cue in cues:
        start = format_ass_time(cue.start)
        end = format_ass_time(cue.end)
        base_text = _base_event_text(cue, template, keywords)
        events.append((
            1,
            f"Dialogue: 1,{start},{end},Default,,0,0,0,,{{\\an2\\pos(540,{1920 - template.margin_v}){cue_fade}}}{base_text}",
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
        *extra_styles,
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
    title_text: str = "",
    title_subtitle: str = "",
    title_y: int = 360,
    title_color: str = "blanco",
    title_fade: bool = True,
) -> SubtitleArtifacts:
    """Genera los archivos .ass y .srt para un clip en su línea de tiempo final."""
    template = SUBTITLE_TEMPLATES.get(template_key, SUBTITLE_TEMPLATES["moderno"])
    words = apply_keep_ranges_to_words(transcript, keep_ranges, video_duration)
    if not words:
        raise ValueError("No hay palabras transcritas dentro del rango del clip; no se pueden generar subtítulos.")
    keyword_set = normalize_keyword_set(keywords)
    cues = build_cues(words, template, max_words=max_words)
    output_duration = round(sum(max(0.0, b - a) for a, b in keep_ranges), 3)
    ass_path = Path(ass_path)
    srt_path = Path(srt_path)
    ass_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    ass_path.write_text(
        build_ass(
            cues,
            template,
            keyword_set,
            title_text=title_text,
            title_subtitle=title_subtitle,
            title_y=title_y,
            title_color=title_color,
            title_fade=title_fade,
            output_duration=output_duration,
        ),
        encoding="utf-8",
    )
    srt_path.write_text(build_srt(cues), encoding="utf-8")
    used_keywords = sorted(keyword_set)
    return SubtitleArtifacts(
        ass_path=ass_path,
        srt_path=srt_path,
        cue_count=len(cues),
        word_count=len(words),
        output_duration=output_duration,
        keywords_used=used_keywords,
    )
