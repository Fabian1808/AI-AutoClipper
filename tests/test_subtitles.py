"""Pruebas de subtítulos ASS/SRT, palabras activas, keywords y recorte de silencios."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai.clip_ranker import RankOptions
from config import PRESETS, SUBTITLE_TEMPLATES, get_preset
from core.frame_planner import (
    build_keep_ranges,
    build_piecewise_x_expression,
    target_crop_width,
)
from core.subtitle_generator import (
    TimedWord,
    apply_keep_ranges_to_words,
    apply_subtitle_overrides,
    build_ass,
    build_cues,
    build_srt,
    compute_title_y,
    format_clip_subtitles_for_editor,
    generate_subtitles,
    normalize_keyword_set,
    parse_editor_subtitles,
    resolve_overlay_title,
    wrap_title_lines,
)
from core.video_loader import derive_video_title

from conftest import make_transcript


def test_apply_keep_ranges_remaps_words_after_removed_silence():
    transcript = {
        "segments": [{
            "start": 0.0, "end": 10.0,
            "words": [
                {"start": 0.0, "end": 1.0, "word": "Hola"},
                {"start": 1.0, "end": 2.0, "word": " mundo"},
                {"start": 8.0, "end": 9.0, "word": " final"},
            ],
        }]
    }
    # Se recorta el silencio de 2.0 a 8.0: las palabras 0-2 quedan en 0-2, y 8-9 pasa a 2-3.
    words = apply_keep_ranges_to_words(transcript, [(0.0, 2.0), (8.0, 9.0)], video_duration=10.0)
    assert [w.text for w in words] == ["Hola", "mundo", "final"]
    assert [(w.start, w.end) for w in words] == [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)]
    assert words[1].space_before is True
    assert words[2].space_before is True


def test_apply_keep_ranges_ignores_words_outside_ranges():
    transcript = {"segments": [{"start": 0, "end": 5, "words": [
        {"start": 0.0, "end": 0.5, "word": "fuera"}, {"start": 4.0, "end": 4.8, "word": "dentro"},
    ]}]}
    words = apply_keep_ranges_to_words(transcript, [(3.5, 5.0)], video_duration=5.0)
    assert [w.text for w in words] == ["dentro"]


def test_apply_keep_ranges_empty_ranges_returns_empty():
    transcript = make_transcript(5.0)
    assert apply_keep_ranges_to_words(transcript, [], video_duration=5.0) == []


def test_build_cues_respects_word_limit_and_punctuation():
    template = SUBTITLE_TEMPLATES["moderno"]
    words = [
        TimedWord(start=0.0, end=0.3, text="Uno", space_before=False),
        TimedWord(start=0.3, end=0.6, text="dos", space_before=True),
        TimedWord(start=0.6, end=0.9, text="tres.", space_before=True),
        TimedWord(start=1.6, end=1.9, text="Pausa", space_before=True),
        TimedWord(start=1.9, end=2.2, text="cuatro", space_before=True),
        TimedWord(start=2.2, end=2.5, text="cinco.", space_before=True),
    ]
    cues = build_cues(words, template, max_words=2)
    # Con límite de 2 palabras: [Uno dos] [tres. Pausa] [cuatro cinco.].
    assert [[" ".join(w.text for w in c.words) for c in cues]] == [[
        "Uno dos", "tres. Pausa", "cuatro cinco.",
    ]]
    for cue in cues:
        assert 1 <= len(cue.words) <= 2
        assert cue.end > cue.start
        assert cue.start >= 0
    # Sin solapamientos entre tarjetas consecutivas.
    for prev, nxt in zip(cues, cues[1:]):
        assert prev.end <= nxt.start + 0.001
    flat = [w.text for c in cues for w in c.words]
    assert flat == [w.text for w in words]

    # Pausa larga (>0.75 s) y final de frase con pausa (>0.12 s) también rompen la tarjeta,
    # aunque no se haya alcanzado el límite de palabras.
    punct_words = [
        TimedWord(start=0.0, end=0.3, text="Hola", space_before=False),
        TimedWord(start=0.3, end=0.6, text="mundo.", space_before=True),
        TimedWord(start=0.8, end=1.1, text="Sigue", space_before=True),   # final de frase + pausa de 0.2
        TimedWord(start=1.1, end=1.4, text="aquí", space_before=True),
        TimedWord(start=2.3, end=2.6, text="Pausa", space_before=True),  # pausa de 0.9
        TimedWord(start=2.6, end=2.9, text="final", space_before=True),
    ]
    punct_cues = build_cues(punct_words, template, max_words=8)
    assert [" ".join(w.text for w in c.words) for c in punct_cues] == [
        "Hola mundo.", "Sigue aquí", "Pausa final",
    ]
    # Una pausa de 0.2 s sin puntuación final no rompe la tarjeta.
    no_break = [
        TimedWord(start=0.0, end=0.3, text="Hola", space_before=False),
        TimedWord(start=0.5, end=0.8, text="mundo", space_before=True),
    ]
    assert [" ".join(w.text for w in c.words) for c in build_cues(no_break, template, max_words=8)] == ["Hola mundo"]


def test_build_cues_handles_empty_input():
    assert build_cues([], SUBTITLE_TEMPLATES["moderno"]) == []


def test_build_ass_has_base_and_active_word_layers_and_keywords():
    template = SUBTITLE_TEMPLATES["impacto"]
    words = [
        TimedWord(start=0.0, end=0.5, text="Aprender", space_before=False),
        TimedWord(start=0.5, end=1.0, text="es", space_before=True),
        TimedWord(start=1.0, end=1.5, text="clave", space_before=True),
    ]
    cues = build_cues(words, template, max_words=4)
    assert len(cues) == 1
    content = build_ass(cues, template, normalize_keyword_set(["clave"]))
    assert "[Script Info]" in content
    assert "PlayResX: 1080" in content and "PlayResY: 1920" in content
    assert "Style: Default,DejaVu Sans" in content
    # Una tarjeta base (capa 1) + 3 eventos de palabra activa (capa 2).
    assert content.count("Dialogue: 1,") == 1
    assert content.count("Dialogue: 2,") == 3
    # Impacto usa mayúsculas en la tarjeta base y en las palabras activas.
    assert "APRENDER ES" in content
    assert "CLAVE" in content
    # La palabra clave lleva color de acento; el acento de impacto es amarillo (&H0000E5FF -> 00E5FF).
    assert "\\c&H00E5FF&" in content
    # La geometría de posición se ajusta a vertical 1080x1920.
    assert "\\pos(540," in content
    assert "\\alpha&HFF&" in content  # palabras inactivas ocultas en la capa superior


def test_build_ass_without_keywords_still_valid():
    template = SUBTITLE_TEMPLATES["minimal"]
    cues = build_cues([TimedWord(0.0, 1.0, "Hola mundo", False)], template)
    content = build_ass(cues, template, set())
    assert "Dialogue: 1," in content
    assert "\\c&H" not in content.split("[Events]")[1].split("Dialogue: 1,")[1].split("\n")[0]


def test_build_srt_format_is_valid():
    template = SUBTITLE_TEMPLATES["moderno"]
    cues = build_cues([
        TimedWord(0.0, 0.5, "Hola", False),
        TimedWord(0.5, 1.25, "mundo", True),
    ], template, max_words=4)
    srt = build_srt(cues)
    blocks = [b for b in srt.strip().split("\n\n") if b.strip()]
    assert len(blocks) == len(cues) == 1
    lines = blocks[0].splitlines()
    assert lines[0] == "1"
    assert lines[1] == "00:00:00,000 --> 00:00:01,250"
    assert lines[2] == "Hola mundo"


def test_generate_subtitles_writes_ass_and_srt(tmp_path: Path, transcript_path: Path):
    duration = 12.0
    ranges = [(0.0, 6.0), (8.0, 12.0)]
    artifacts = generate_subtitles(
        make_transcript(duration), keep_ranges=ranges, video_duration=duration, keywords=["clave", "estudiar"],
        template_key="neon", max_words=4, ass_path=tmp_path / "clip.ass", srt_path=tmp_path / "clip.srt",
    )
    assert artifacts.ass_path.is_file() and artifacts.srt_path.is_file()
    assert artifacts.cue_count >= 3
    assert artifacts.word_count > 0
    assert artifacts.output_duration == pytest.approx(10.0, abs=0.01)
    ass = artifacts.ass_path.read_text(encoding="utf-8")
    srt = artifacts.srt_path.read_text(encoding="utf-8")
    assert "Style: Default,DejaVu Sans" in ass
    assert "\\c&H" in ass
    assert "-->" in srt
    # Ninguna marca de tiempo SRT debe superar la duración editada (10 s).
    for line in srt.splitlines():
        if "-->" in line:
            end = line.split("-->")[1].strip()
            h, m, s = end.split(":")
            seconds = int(h) * 3600 + int(m) * 60 + float(s.replace(",", "."))
            assert seconds <= 10.05


def test_generate_subtitles_without_words_fails(tmp_path: Path):
    empty = {"segments": []}
    with pytest.raises(ValueError, match="No hay palabras"):
        generate_subtitles(empty, keep_ranges=[(0.0, 5.0)], video_duration=5.0, keywords=[],
                           ass_path=tmp_path / "a.ass", srt_path=tmp_path / "a.srt")


def test_templates_have_expected_accents_and_keys():
    assert set(SUBTITLE_TEMPLATES) == {"moderno", "impacto", "minimal", "educativo", "neon", "ejecutivo"}
    for key, tpl in SUBTITLE_TEMPLATES.items():
        assert tpl.key == key
        assert tpl.font_size >= 50
        assert tpl.accent.startswith("&H")
        assert 2 <= tpl.max_words <= 8


# --------------------------------------------------------------- frame planner
def test_build_keep_ranges_removes_long_silence_with_padding():
    # Clip de 10 s: habla 0.2-1.0, hueco de 3 s, habla 4.0-5.0 y 5.4-9.9.
    words = [
        {"start": 0.2, "end": 1.0},
        {"start": 4.0, "end": 5.0},
        {"start": 5.4, "end": 9.9},
    ]
    plan = build_keep_ranges(0.0, 10.0, words, enabled=True, silence_min_duration=1.0)
    # El hueco de 1.0 -> 4.0 se recorta dejando márgenes (pad_after 0.12 s, pad_before 0.15 s):
    # se elimina (1.12, 3.85) = 2.73 s, por debajo del 35 % de 10 s (3.5 s).
    assert len(plan.keep_ranges) == 2
    assert plan.keep_ranges[0] == (0.0, 1.12)
    assert plan.keep_ranges[1] == (3.85, 10.0)
    assert plan.removed_seconds == pytest.approx(2.73, abs=0.01)
    assert plan.removed_ranges == [(1.12, 3.85)]
    assert plan.output_duration == pytest.approx(10.0 - plan.removed_seconds, abs=0.01)
    assert sum(b - a for a, b in plan.keep_ranges) == pytest.approx(plan.output_duration, abs=0.01)
    assert plan.keep_ranges[0][0] == 0.0
    assert plan.keep_ranges[-1][1] == 10.0


def test_build_keep_ranges_skips_removal_when_it_would_exceed_cap():
    # En un clip de 6 s el mismo hueco (2.73 s) supera el 35 % (2.1 s): no se recorta nada.
    words = [
        {"start": 0.2, "end": 1.0},
        {"start": 4.0, "end": 5.0},
        {"start": 5.4, "end": 6.0},
    ]
    plan = build_keep_ranges(0.0, 6.0, words, enabled=True, silence_min_duration=1.0)
    assert plan.keep_ranges == [(0.0, 6.0)]
    assert plan.removed_seconds == 0.0
    assert plan.removed_ranges == []


def test_build_keep_ranges_trims_clear_leading_and_trailing_silence():
    # Silencio inicial de 1.5 s: se quita 0-1.35 (deja 0.15 s de margen antes de la primera palabra).
    lead_words = [
        {"start": 1.5, "end": 2.5}, {"start": 2.6, "end": 3.5},
        {"start": 3.6, "end": 5.5}, {"start": 11.3, "end": 11.6},
    ]
    lead_plan = build_keep_ranges(0.0, 12.0, lead_words, enabled=True, silence_min_duration=1.0)
    assert lead_plan.keep_ranges == [(1.35, 12.0)]
    assert lead_plan.removed_ranges == [(0.0, 1.35)]
    assert lead_plan.removed_seconds == pytest.approx(1.35, abs=0.01)

    # Silencio final de 2 s en un clip de 6 s: se quita 4.12-6.0 (deja 0.12 s tras la última palabra).
    tail_words = [
        {"start": 0.2, "end": 1.0}, {"start": 1.1, "end": 2.0},
        {"start": 2.1, "end": 3.0}, {"start": 3.1, "end": 4.0},
    ]
    tail_plan = build_keep_ranges(0.0, 6.0, tail_words, enabled=True, silence_min_duration=1.0)
    assert tail_plan.keep_ranges == [(0.0, 4.12)]
    assert tail_plan.removed_ranges == [(4.12, 6.0)]
    assert tail_plan.removed_seconds == pytest.approx(1.88, abs=0.01)


def test_build_keep_ranges_disabled_keeps_everything():
    words = [{"start": 0.2, "end": 1.0}, {"start": 5.0, "end": 6.0}]
    plan = build_keep_ranges(0.0, 6.0, words, enabled=False)
    assert plan.keep_ranges == [(0.0, 6.0)]
    assert plan.removed_seconds == 0.0
    assert plan.output_duration == 6.0


def test_build_keep_ranges_respects_max_removal_ratio():
    # 20 s de clip con silencios enormes: nunca debe quitar más del 35 %.
    words = [{"start": 0.1, "end": 0.6}, {"start": 19.4, "end": 19.9}]
    plan = build_keep_ranges(0.0, 20.0, words, enabled=True, silence_min_duration=0.5, max_removal_ratio=0.35)
    assert plan.removed_seconds <= 7.0 + 0.02
    assert plan.output_duration >= 13.0 - 0.02


def test_build_keep_ranges_without_words_is_noop():
    plan = build_keep_ranges(1.0, 5.0, [], enabled=True)
    assert plan.keep_ranges == [(1.0, 5.0)]
    assert plan.removed_seconds == 0.0


def test_target_crop_width_is_even_and_9_16():
    assert target_crop_width(1920, 1080) == 608  # 1080*9/16 = 607.5 -> redondeo par 608
    assert target_crop_width(640, 360) == 202     # 360*9/16 = 202.5 -> redondeo par 202
    assert target_crop_width(360, 640) == 360     # nunca supera el ancho original
    assert target_crop_width(100, 100) == 56
    # Siempre par y nunca mayor que el ancho original.
    for width, height in ((1280, 720), (720, 1280), (1080, 1920), (300, 200), (101, 101)):
        result = target_crop_width(width, height)
        assert result % 2 == 0 and 0 < result <= width


def test_piecewise_x_expression_builds_piecewise_linear_curve():
    expr = build_piecewise_x_expression([(0.0, 100.0), (2.0, 300.0), (4.0, 200.0)])
    # Tramo 1 (t<2): 100 + 100·t; tramo 2 (t>=2): 300 - 50·(t-2).
    assert expr == "if(lt(t,2.000),(100.00+(100.0000)*(t-0.000)),(300.00+(-50.0000)*(t-2.000)))"
    # Un único punto debe ser una constante; sin puntos, cero.
    assert float(build_piecewise_x_expression([(0.0, 123.0)])) == 123.0
    assert build_piecewise_x_expression([]) == "0"


def test_presets_change_real_selection_and_edit_parameters():
    keys = {"viral", "educativo", "profesional", "podcast", "gaming", "general"}
    assert set(PRESETS) == keys
    # Los pesos normalizados suman 1 y difieren entre presets.
    viral = PRESETS["viral"].weights.normalized().model_dump()
    educativo = PRESETS["educativo"].weights.normalized().model_dump()
    assert abs(sum(viral.values()) - 1.0) < 1e-6
    assert abs(sum(educativo.values()) - 1.0) < 1e-6
    assert viral["retencion"] > educativo["retencion"]
    assert educativo["claridad"] > viral["claridad"]
    # Los presets también cambian la edición real (plantilla, encuadre, zoom, palabras).
    assert PRESETS["viral"].template == "impacto" and PRESETS["viral"].zoom is True
    assert PRESETS["educativo"].framing == "blur" and PRESETS["educativo"].zoom is False
    assert PRESETS["podcast"].framing == "rostro"
    assert PRESETS["gaming"].framing == "blur" and PRESETS["gaming"].words_per_caption == 3
    assert len({p.template for p in PRESETS.values()}) >= 4
    assert len({p.words_per_caption for p in PRESETS.values()}) >= 3
    # Duraciones ideales dentro del rango permitido 15-90.
    for preset in PRESETS.values():
        assert 15 <= preset.ideal_min <= preset.ideal_max <= 90
        assert preset.min_score > 0
        assert get_preset(preset.key) is preset
    assert get_preset("desconocido").key == "general"
    assert get_preset(None).key == "general"


def test_derive_video_title_filters_generic_filenames_and_uses_metadata():
    assert derive_video_title("videoplayback.mp4") == ""
    assert derive_video_title("download_123.mp4") == ""
    assert derive_video_title("VID_20261226_123456.mp4") == ""
    assert derive_video_title("1234567890.mp4") == ""
    assert derive_video_title("videoplayback.mp4", meta_title="Reto de 30 días en un supermercado") == (
        "Reto de 30 días en un supermercado"
    )
    assert derive_video_title("como_aprender_python-rapido.mp4") == "como aprender python rapido"


def test_title_wrapping_resolution_and_ass_centering():
    assert wrap_title_lines("") == []
    lines = wrap_title_lines("Sobrevive en un supermercado por un millón de dólares", max_chars=24, max_lines=3)
    assert 2 <= len(lines) <= 3
    assert all(len(line) <= 28 for line in lines)

    assert resolve_overlay_title("Video Grande", "Momento 1", "video") == ("Video Grande", "")
    assert resolve_overlay_title("Video Grande", "Momento 1", "clip") == ("Momento 1", "")
    assert resolve_overlay_title("Video Grande", "Momento 1", "both") == ("Video Grande", "Momento 1")
    assert resolve_overlay_title("", "Momento 1", "video") == ("Momento 1", "")

    # 16:9 blur: foreground top = (1920 - 608)/2 = 656 -> título centrado en la banda superior.
    y_blur = compute_title_y("blur", 1920, 1080)
    assert 300 <= y_blur <= 500
    assert compute_title_y("rostro", 1920, 1080) == 250
    assert compute_title_y("vertical", 1080, 1920) == 250

    words = [TimedWord(start=0.0, end=0.5, text="Hola", space_before=False), TimedWord(start=0.5, end=1.0, text="mundo", space_before=True)]
    template = SUBTITLE_TEMPLATES["moderno"]
    cues = build_cues(words, template)
    ass = build_ass(
        cues,
        template,
        title_text="Reto en el supermercado por $1M",
        title_subtitle="Día 1",
        title_y=y_blur,
        output_duration=10.0,
    )
    assert "Style: Title," in ass
    assert "Style: TitleSub," in ass
    assert rf"\an5\pos(540,{y_blur})" in ass
    # Capa activa no debe duplicar la caja oscura en BorderStyle=3.
    active_lines = [line for line in ass.splitlines() if line.startswith("Dialogue: 2,")]
    assert active_lines and all(r"\3a&HFF&\4a&HFF&" in line for line in active_lines)
    # Por defecto incluye animación fade en título y subtítulos.
    assert r"\fad(320,240)" in ass
    assert r"\fad(60,40)" in ass

    # Color y posición personalizables + opción sin fade.
    assert compute_title_y("blur", 1920, 1080, "alto") == 210
    assert compute_title_y("blur", 1920, 1080, "bajo") > compute_title_y("blur", 1920, 1080, "alto")
    ass_plain = build_ass(
        cues, template, title_text="Título", title_y=210, title_color="amarillo", title_fade=False, output_duration=5.0
    )
    assert "&H0066D1FF" in ass_plain
    assert r"\fad(" not in ass_plain


def test_subtitle_overrides_edit_preserve_timing_and_roundtrip_editor():
    transcript = {
        "segments": [
            {
                "id": 7,
                "start": 1.0,
                "end": 3.0,
                "text": "sleeve grocery store",
                "words": [
                    {"start": 1.0, "end": 1.6, "word": "sleeve"},
                    {"start": 1.6, "end": 2.3, "word": " grocery"},
                    {"start": 2.3, "end": 3.0, "word": " store"},
                ],
            }
        ]
    }
    text = format_clip_subtitles_for_editor(transcript, 0.5, 4.0)
    assert text == "7 | sleeve grocery store"
    parsed = parse_editor_subtitles("7 | leave grocery store\n\nlinea sin separador")
    assert parsed == {"7": "leave grocery store"}
    updated = apply_subtitle_overrides(transcript, parsed)
    assert updated["segments"][0]["text"] == "leave grocery store"
    # Mismo número de palabras -> conserva timestamps exactos.
    assert [w["start"] for w in updated["segments"][0]["words"]] == [1.0, 1.6, 2.3]
    assert transcript["segments"][0]["text"] == "sleeve grocery store"  # original intacto
    # Distinto número de palabras -> redistribuye dentro del segmento.
    updated_multi = apply_subtitle_overrides(transcript, {"7": "salir de esta tienda"})
    assert len(updated_multi["segments"][0]["words"]) == 4
    assert updated_multi["segments"][0]["words"][0]["start"] == 1.0
    assert updated_multi["segments"][0]["words"][-1]["end"] == pytest.approx(3.0)
