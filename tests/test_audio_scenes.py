"""Pruebas de extracción de audio, detección de silencios y detección de escenas."""
from __future__ import annotations

import wave
from pathlib import Path

from core.audio_extractor import detect_silences, extract_audio
from core.scene_detector import detect_scenes

from conftest import FFMPEG, make_video, requires_ffmpeg, run_cmd


@requires_ffmpeg
def test_extract_audio_produces_16k_mono_pcm(sample_video: Path, tmp_path: Path):
    wav = extract_audio(sample_video, tmp_path / "audio.wav")
    assert wav.is_file() and wav.stat().st_size > 44
    with wave.open(str(wav), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        duration = wf.getnframes() / wf.getframerate()
    assert 11.7 <= duration <= 12.3


@requires_ffmpeg
def test_extract_audio_does_not_modify_original(sample_video: Path, tmp_path: Path):
    import hashlib

    before = hashlib.sha256(sample_video.read_bytes()).hexdigest()
    extract_audio(sample_video, tmp_path / "audio.wav")
    assert hashlib.sha256(sample_video.read_bytes()).hexdigest() == before


@requires_ffmpeg
def test_detect_silences_finds_real_gaps(tmp_path: Path):
    # Tono 0-2s, silencio 2-5s, tono 5-7s, silencio 7-10s, tono 10-12s.
    wav = tmp_path / "gaps.wav"
    run_cmd([
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=3",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=3",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
        "-filter_complex", "[0:a][1:a][2:a][3:a][4:a]concat=n=5:v=0:a=1[a]",
        "-map", "[a]", "-ar", "16000", "-ac", "1", str(wav),
    ])
    spans = detect_silences(wav, noise_db=-35.0, min_silence=0.5)
    assert len(spans) >= 2
    long_spans = [s for s in spans if s.duration >= 2.0]
    assert len(long_spans) >= 2
    assert any(1.5 <= s.start <= 2.5 for s in long_spans)
    assert any(6.5 <= s.start <= 7.5 for s in long_spans)
    for span in spans:
        assert span.end >= span.start
        assert abs((span.end - span.start) - span.duration) < 0.02


@requires_ffmpeg
def test_detect_silences_returns_empty_for_continuous_tone(tmp_path: Path):
    wav = tmp_path / "tono.wav"
    run_cmd([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
             "-i", "sine=frequency=440:duration=4", "-ar", "16000", "-ac", "1", str(wav)])
    spans = detect_silences(wav, noise_db=-35.0, min_silence=0.5)
    # Puede detectar el brevísimo silencio final; no debe haber huecos largos internos.
    assert all(s.duration < 1.0 for s in spans)


@requires_ffmpeg
def test_detect_scenes_finds_cuts_between_solid_colors(tmp_path: Path):
    video = tmp_path / "escenas.mp4"
    run_cmd([
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=25:d=4",
        "-f", "lavfi", "-i", "color=c=red:s=320x180:r=25:d=4",
        "-f", "lavfi", "-i", "color=c=green:s=320x180:r=25:d=4",
        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
        "-map", "[v]", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(video),
    ])
    progress: list[tuple[float, str]] = []
    result = detect_scenes(str(video), duration=12.0, fps=25.0, progress_cb=lambda f, m: progress.append((f, m)))
    assert result.note == ""
    assert result.engine == "pyscenedetect"
    assert len(result.cuts) >= 2
    assert any(3.2 <= cut <= 4.8 for cut in result.cuts), result.cuts
    assert any(7.2 <= cut <= 8.8 for cut in result.cuts), result.cuts
    assert len(result.scenes) >= 3
    assert progress and progress[-1][0] == 1.0


@requires_ffmpeg
def test_detect_scenes_on_missing_file_is_non_fatal(tmp_path: Path):
    result = detect_scenes(str(tmp_path / "no_existe.mp4"), duration=10.0)
    assert result.scenes == []
    assert result.cuts == []
    assert "No se pudieron detectar escenas" in result.note or result.note


@requires_ffmpeg
def test_sample_video_has_some_scenes(sample_video: Path):
    result = detect_scenes(str(sample_video), duration=12.0, fps=25.0)
    assert result.note == ""
    assert len(result.scenes) >= 1
    # Las escenas no deben salirse de la duración real.
    for scene in result.scenes:
        assert 0.0 <= scene["start"] < scene["end"] <= 12.5
