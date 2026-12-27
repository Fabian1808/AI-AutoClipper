"""Construcción de prompts para análisis de momentos y metadatos de clips."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from config import LANGUAGES, Preset
from core.utils import format_clock

SYSTEM_ANALYST = (
    "Eres un editor senior de video y estratega de contenido especializado en clips verticales para TikTok, "
    "YouTube Shorts e Instagram Reels. Analizas transcripciones con timestamps reales y eliges momentos "
    "autónomos, interesantes y fieles al contenido. Nunca inventas información, citas ni tiempos. "
    "Respondes EXCLUSIVAMENTE con un objeto JSON válido, sin Markdown ni explicaciones."
)

SYSTEM_METADATA = (
    "Eres copywriter senior de contenido vertical. Escribes títulos y descripciones fieles al fragmento, "
    "atractivos sin clickbait engañoso. Respondes EXCLUSIVAMENTE con un objeto JSON válido."
)

JSON_EXAMPLE = {
    "clips": [
        {
            "start": 42.5,
            "end": 78.0,
            "title": "Título breve y atractivo",
            "hook": "Frase o gancho que resume por qué engancha",
            "description": "Descripción sugerida para publicar, con 2 o 3 hashtags relevantes.",
            "summary": "Resumen objetivo del contenido del fragmento.",
            "category": "consejo",
            "keywords": ["palabra clave", "concepto importante"],
            "scores": {
                "interes": 8, "claridad": 8, "coherencia": 9, "contexto": 8,
                "retencion": 8, "inicio": 8, "cierre": 8,
            },
        }
    ]
}


@dataclass(slots=True)
class TranscriptChunk:
    index: int
    total: int
    start: float
    end: float
    text: str
    segment_count: int


def transcript_lines(segments: list[dict[str, Any]]) -> list[tuple[float, float, str]]:
    lines: list[tuple[float, float, str]] = []
    for segment in segments:
        text = " ".join(str(segment.get("text") or "").split())
        if not text:
            continue
        try:
            start = float(segment.get("start", 0.0))
            end = float(segment.get("end", start))
        except (TypeError, ValueError):
            continue
        if end < start:
            continue
        lines.append((max(0.0, start), max(start, end), text))
    return lines


def build_chunks(
    segments: list[dict[str, Any]], *, chunk_seconds: float = 330.0, max_chars: int = 4800, overlap: int = 1
) -> list[TranscriptChunk]:
    """Divide la transcripción en tramos temporales con un pequeño solapamiento de contexto."""
    lines = transcript_lines(segments)
    if not lines:
        return []
    raw_groups: list[list[tuple[float, float, str]]] = []
    current: list[tuple[float, float, str]] = []
    current_chars = 0
    for line in lines:
        start, end, text = line
        projected_duration = end - current[0][0] if current else 0.0
        if current and (projected_duration > chunk_seconds or current_chars + len(text) > max_chars):
            raw_groups.append(current)
            # Solapamiento: últimas frases del tramo anterior para no perder contexto en el corte.
            current = current[-overlap:] if overlap > 0 else []
            current_chars = sum(len(item[2]) + 20 for item in current)
            # Evitar grupos que solo contengan el solapamiento si el tramo previo era diminuto.
        current.append(line)
        current_chars += len(text) + 20
    if current:
        raw_groups.append(current)

    # Eliminar duplicados exactos de grupos consecutivos.
    groups: list[list[tuple[float, float, str]]] = []
    for group in raw_groups:
        if not group:
            continue
        if groups and [item[0] for item in group] == [item[0] for item in groups[-1]]:
            continue
        groups.append(group)

    chunks: list[TranscriptChunk] = []
    total = len(groups)
    for i, group in enumerate(groups, start=1):
        text = "\n".join(
            f"[{format_clock(s)} -> {format_clock(e)}] {t}" for s, e, t in group
        )
        chunks.append(
            TranscriptChunk(
                index=i, total=total, start=group[0][0], end=group[-1][1], text=text, segment_count=len(group)
            )
        )
    return chunks


def _metadata_language_label(audio_language: str, metadata_language: str = "es") -> str:
    chosen = (metadata_language or "es").lower()
    if chosen == "auto":
        chosen = (audio_language or "es").lower()
    if chosen == "auto":
        return "el mismo idioma que el audio"
    return LANGUAGES.get(chosen, chosen)


def build_analysis_prompts(
    chunk: TranscriptChunk,
    *,
    preset: Preset,
    video_duration: float,
    min_duration: float,
    max_duration: float,
    clip_count: int,
    requested: int,
    audio_language: str,
    video_title: str = "",
    metadata_language: str = "es",
) -> tuple[str, str]:
    language_label = LANGUAGES.get(audio_language, "Detección automática")
    output_lang_label = _metadata_language_label(audio_language, metadata_language)
    duration_hint = (
        f"Entre {max(min_duration, preset.ideal_min):.0f} y {min(max_duration, preset.ideal_max):.0f} segundos "
        f"(objetivo ideal ≈ {min(max(preset.target_duration, min_duration), max_duration):.0f} s). "
        f"Límites absolutos: {min_duration:.0f}-{max_duration:.0f} s."
    )
    title_line = f"- Título/tema general del video original: {video_title}\n" if video_title else ""
    user = f"""Analiza el siguiente tramo de la transcripción de un video y propón los mejores momentos para convertirlos en clips verticales.

## Contexto del trabajo
{title_line}- Duración total real del video: {video_duration:.1f} s.
- Este tramo es el {chunk.index} de {chunk.total} y abarca de {chunk.start:.1f} s a {chunk.end:.1f} s.
- Preset editorial: {preset.label}.
- Criterio principal del preset: {preset.prompt_focus}
- Instrucción adicional del preset: {preset.extra_instructions}
- Duración de cada clip: {duration_hint}
- El usuario quiere {clip_count} clip(s) en total. Para este tramo, devuelve como máximo {requested} candidato(s) fuerte(s) (mínimo 1 si existe algún momento aprovechable).
- Idioma del audio declarado: {language_label}. Escribe title, hook, description y summary en {output_lang_label}; la transcripción puede estar en cualquier idioma.

## Reglas obligatorias
1. Usa EXCLUSIVAMENTE los timestamps reales que aparecen entre corchetes en la transcripción. No inventes tiempos ni contenido.
2. `start` y `end` van en segundos (números, no texto), con `0 <= start < end <= {video_duration:.2f}`. Preferentemente dentro de este tramo ({chunk.start:.1f}-{chunk.end:.1f} s), salvo que necesites incluir la frase inmediatamente anterior o posterior del solapamiento.
3. Cada clip debe empezar y terminar en límites de frase o idea completa. No cortes palabras, preguntas sin respuesta ni explicaciones a la mitad. Incluye el contexto mínimo para que se entienda por sí solo.
4. Busca momentos que realmente aporten valor: historias, consejos útiles, opiniones fundamentadas, preguntas con respuesta, explicaciones completas, momentos sorprendentes, reflexiones, contenido educativo o humor genuino. No elijas por palabras llamativas sueltas.
5. No propongas clips duplicados ni dos versiones del mismo momento. Busca variedad temática.
6. `title`: atractivo, fiel y específico, máximo 70 caracteres, sin comillas ni emojis. `description`: 1-2 frases para publicar, máximo 220 caracteres, con 2-3 hashtags relevantes. `hook`: por qué engancha. `summary`: resumen objetivo.
7. `category`: una de historia, consejo, opinion, pregunta_respuesta, explicacion, sorpresa, reflexion, educativo, humor, otro.
8. `keywords`: entre 2 y 8 palabras o expresiones cortas relevantes que aparezcan realmente en el fragmento (se usarán para resaltar subtítulos). No incluyas palabras vacías.
9. `scores`: puntúa de 0 a 10 cada criterio con honestidad y capacidad de discriminación: interes, claridad, coherencia, contexto, retencion, inicio, cierre. Un clip mediocre debe tener notas bajas. El inicio y el cierre deben poder funcionar solos. No pongas todo 8 o 9.
10. Si no hay ningún momento suficientemente bueno, devuelve {{"clips": []}}. No rellenes con contenido trivial.

## Formato de salida exacto (solo JSON)
{json.dumps(JSON_EXAMPLE, ensure_ascii=False, indent=2)}

## Transcripción del tramo {chunk.index}/{chunk.total}
{chunk.text}
"""
    return SYSTEM_ANALYST, user


def build_metadata_prompts(
    *,
    transcript_text: str,
    current_title: str,
    preset: Preset,
    duration: float,
    audio_language: str,
    video_title: str = "",
    metadata_language: str = "es",
) -> tuple[str, str]:
    example = {
        "title": "Nuevo título atractivo y fiel",
        "description": "Descripción sugerida con 2 o 3 hashtags relevantes.",
        "hook": "Por qué este fragmento engancha.",
        "keywords": ["palabra clave", "concepto"],
    }
    output_lang_label = _metadata_language_label(audio_language, metadata_language)
    context_title = f"- Video original: {video_title}\n" if video_title else ""
    user = f"""Regenera el título, la descripción, el gancho y las keywords de este clip vertical.

{context_title}- Preset editorial: {preset.label}. {preset.prompt_focus}
- Duración del clip: {duration:.1f} s.
- Idioma del audio: {LANGUAGES.get(audio_language, audio_language)}. Escribe los metadatos en {output_lang_label}.
- Título actual (puedes mejorarlo, no lo copies sin cambios): {current_title or '(sin título)'}

Reglas:
1. Fidelidad absoluta a lo que se dice en el fragmento; nada de afirmaciones que no estén en la transcripción.
2. `title`: máximo 70 caracteres, específico y atractivo, sin comillas ni emojis.
3. `description`: máximo 220 caracteres, con 2-3 hashtags relevantes.
4. `keywords`: 2-8 palabras o expresiones cortas que aparezcan realmente en el fragmento.
5. Devuelve SOLO este JSON:
{json.dumps(example, ensure_ascii=False, indent=2)}

## Transcripción del fragmento
{transcript_text}
"""
    return SYSTEM_METADATA, user


def build_video_title_prompts(
    *,
    excerpt: str,
    video_duration: float,
    audio_language: str,
    filename: str = "",
    metadata_language: str = "es",
) -> tuple[str, str]:
    example = {"title": "Título breve y claro del video original"}
    output_lang_label = _metadata_language_label(audio_language, metadata_language)
    file_hint = f"- Nombre del archivo: {filename}\n" if filename else ""
    user = f"""A partir de los extractos de la transcripción de un video largo, genera UN título corto, atractivo y fiel que resuma el tema o reto principal del video original completo (aparecerá centrado en la parte superior de todos los clips verticales).

{file_hint}- Duración total del video: {video_duration:.1f} s.
- Idioma del audio: {LANGUAGES.get(audio_language, audio_language)}. Escribe el título en {output_lang_label}.

Reglas:
1. Máximo 55 caracteres (ideal 25-50) para que se lea de un vistazo centrado sobre el video vertical.
2. Refleja el video completo, no un detalle aislado de un solo minuto.
3. Sin comillas, sin emojis, sin punto final ni hashtags.
4. Devuelve SOLO este JSON:
{json.dumps(example, ensure_ascii=False, indent=2)}

## Extractos de la transcripción
{excerpt}
"""
    return SYSTEM_METADATA, user


def build_translation_prompts(
    *,
    segments: list[tuple[str, str]],
    target_language: str,
) -> tuple[str, str]:
    target_label = LANGUAGES.get(target_language, target_language)
    example = {
        "segments": [
            {"id": seg_id, "text": f"Traducción natural al {target_label}"}
            for seg_id, _text in segments[:1]
        ]
    }
    lines = "\n".join(f"{seg_id} | {text}" for seg_id, text in segments)
    system = (
        "Eres traductor audiovisual especializado en subtítulos cortos para video vertical (TikTok, Reels, Shorts). "
        "Mantienes exactamente los mismos IDs, un tono natural y frases concisas fieles al original. "
        "Respondes EXCLUSIVAMENTE con un objeto JSON válido."
    )
    user = f"""Traduce cada segmento de subtítulos al idioma: {target_label}.

Reglas:
1. Devuelve exactamente los mismos `id` que recibes, en el mismo orden.
2. Mantén la traducción concisa y natural para subtítulos en pantalla (sin notas ni corchetes).
3. Responde SOLO con JSON en este formato:
{json.dumps(example, ensure_ascii=False, indent=2)}

## Segmentos (id | texto)
{lines}
"""
    return system, user


def requested_candidates_for_chunk(chunk: TranscriptChunk, clip_count: int, total_duration: float) -> int:
    proportion = max(0.0, chunk.end - chunk.start) / max(total_duration, 1.0)
    estimate = max(1, math.ceil(clip_count * proportion))
    # Pedir algunos candidatos extra mejora el ranking y la deduplicación.
    return int(min(6, max(2, estimate + 1, math.ceil(clip_count / max(1, chunk.total)) + 1)))
