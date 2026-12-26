"""Transcripción local con Faster-Whisper (GPU CUDA si está disponible, CPU como alternativa)."""
from __future__ import annotations

import gc
import logging
import os
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import MODELS_DIR
from core.errors import JobCancelled, TranscriptionError

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    transcript: dict[str, Any]
    device: str
    compute_type: str
    note: str = ""
    cached: bool = False


def cuda_device_count() -> int:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except Exception:  # pragma: no cover - depende del entorno
        return 0


def resolve_device(requested: str, compute_type: str = "auto", model_size: str = "small") -> tuple[str, str, str]:
    """Devuelve (device, compute_type, nota) según preferencia y CUDA real."""
    count = cuda_device_count()
    requested = (requested or "auto").lower()
    if requested == "cuda":
        if count < 1:
            raise TranscriptionError(
                "Se seleccionó GPU (CUDA), pero CTranslate2 no detecta ningún dispositivo CUDA. "
                "Cambia el dispositivo a Automático o CPU en Configuración."
            )
        device = "cuda"
        note = "Transcripción en GPU NVIDIA (CUDA)."
    elif requested == "cpu":
        device = "cpu"
        note = "Transcripción en CPU."
    else:
        device = "cuda" if count > 0 else "cpu"
        note = "Transcripción en GPU NVIDIA (CUDA, selección automática)." if device == "cuda" else "Transcripción en CPU (no se detectó CUDA)."
    if compute_type == "auto":
        resolved_compute = "float16" if device == "cuda" else "int8"
    else:
        resolved_compute = compute_type
    if device == "cpu" and resolved_compute == "float16":
        resolved_compute = "int8"
    return device, resolved_compute, note


def _is_cuda_library_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    markers = ("cublas", "cudnn", "cuda", "libcudart", "cudnn_ops", "no kernel image", "out of memory", "gpu")
    return any(marker in text for marker in markers)


def _download_root() -> Path:
    root = MODELS_DIR / "whisper"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _model_cached(model_size: str) -> bool:
    repo = _download_root() / f"models--Systran--faster-whisper-{model_size}"
    snapshots = repo / "snapshots"
    try:
        return snapshots.is_dir() and any(snapshots.iterdir())
    except OSError:
        return False


def _load_model(model_size: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel

    download_root = str(_download_root())
    offline = _model_cached(model_size)
    kwargs: dict[str, Any] = {
        "device": device,
        "compute_type": compute_type,
        "download_root": download_root,
        "cpu_threads": max(4, min(16, (os.cpu_count() or 8) // 2)),
        "num_workers": 1,
    }
    try:
        return WhisperModel(model_size, local_files_only=offline, **kwargs)
    except TypeError:
        # Compatibilidad con versiones que no aceptan local_files_only.
        return WhisperModel(model_size, **kwargs)
    except Exception:
        if not offline:
            raise
        logger.info("Caché local de Whisper incompleta para %s; se reintenta la descarga.", model_size)
        return WhisperModel(model_size, local_files_only=False, **kwargs)


def _load_wav_16k_mono(wav_path: Path):
    """Decodifica el WAV (16 kHz, mono, PCM16) a float32 sin depender de PyAV.

    Faster-Whisper usa internamente PyAV cuando recibe una ruta; decodificar aquí
    con la librería estándar evita incompatibilidades entre versiones de PyAV.
    """
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if rate == 16000 and sample_width == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1).astype(np.float32)
        return np.ascontiguousarray(audio, dtype=np.float32)
    # Cualquier otro WAV (otra frecuencia, 24/32 bits, etc.) se convierte con FFmpeg.
    import subprocess

    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(wav_path), "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
        capture_output=True, timeout=600,
    )
    if proc.returncode != 0 or len(proc.stdout) < 64:
        raise ValueError(proc.stderr.decode("utf-8", errors="replace").strip()[:200] or "FFmpeg no pudo convertir el audio")
    return np.ascontiguousarray(np.frombuffer(proc.stdout, dtype=np.float32), dtype=np.float32)


def _run_transcription(
    model,
    wav_path: Path,
    video_duration: float,
    language: str | None,
    progress_cb: Callable[[float, str], None] | None,
    cancel_check: Callable[[], bool] | None,
) -> tuple[list[dict[str, Any]], Any]:
    try:
        audio_input: Any = _load_wav_16k_mono(wav_path)
    except Exception as exc:  # WAV no PCM: se deja que Whisper lo decodifique
        logger.warning("No se pudo decodificar el WAV con wave (%s); se usa la ruta directa.", exc)
        audio_input = str(wav_path)
    segments_iter, info = model.transcribe(
        audio_input,
        language=language or None,
        task="transcribe",
        beam_size=5,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400, "speech_pad_ms": 150},
        condition_on_previous_text=True,
        temperature=0.0,
    )
    segments: list[dict[str, Any]] = []
    last_report = -1.0
    try:
        for index, segment in enumerate(segments_iter):
            if cancel_check and cancel_check():
                raise JobCancelled("Transcripción cancelada por el usuario")
            start = max(0.0, min(float(segment.start), video_duration))
            end = max(start, min(float(segment.end), video_duration))
            text = " ".join(str(segment.text or "").split())
            if not text or end - start < 0.03:
                continue
            words: list[dict[str, Any]] = []
            for word in segment.words or []:
                raw = str(word.word or "")
                if not raw.strip():
                    continue
                w_start = max(start - 0.2, min(float(word.start), video_duration))
                w_end = max(w_start, min(float(word.end), video_duration))
                if w_start < 0:
                    w_start = 0.0
                if w_end - w_start < 0.005:
                    w_end = min(video_duration, w_start + 0.02)
                words.append({
                    "start": round(w_start, 3),
                    "end": round(w_end, 3),
                    "word": raw,
                    "probability": round(float(word.probability or 0.0), 4),
                })
            segments.append({
                "id": len(segments),
                "start": round(start, 3),
                "end": round(end, 3),
                "text": text,
                "words": words,
                "avg_logprob": round(float(segment.avg_logprob or 0.0), 4),
                "no_speech_prob": round(float(segment.no_speech_prob or 0.0), 4),
            })
            if progress_cb and video_duration > 0:
                fraction = min(1.0, end / video_duration)
                if fraction - last_report >= 0.015 or fraction >= 1.0:
                    last_report = fraction
                    progress_cb(fraction, f"Transcribiendo… {int(fraction * 100)}% ({len(segments)} segmentos)")
    finally:
        try:
            segments_iter.close()
        except Exception:
            pass
    return segments, info


def transcribe_audio(
    wav_path: str | Path,
    *,
    video_duration: float,
    model_size: str = "small",
    requested_device: str = "auto",
    compute_type: str = "auto",
    language: str | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> TranscriptionResult:
    """Transcribe un WAV local y devuelve segmentos con timestamps y palabras.

    Si el dispositivo es `auto` y CUDA falla por librerías ausentes u OOM,
    reintenta automáticamente en CPU dejando constancia en la nota.
    """
    wav_path = Path(wav_path)
    if not wav_path.is_file() or wav_path.stat().st_size <= 44:
        raise TranscriptionError("El archivo de audio para transcribir no existe o está vacío.")
    device, resolved_compute, note = resolve_device(requested_device, compute_type, model_size)
    attempts = [(device, resolved_compute)]
    if device == "cuda" and (requested_device or "auto") == "auto":
        attempts.append(("cpu", "int8"))
    last_error: Exception | None = None
    for attempt_device, attempt_compute in attempts:
        model = None
        try:
            logger.info(
                "Cargando Faster-Whisper model=%s device=%s compute=%s (¿caché local?? %s)",
                model_size, attempt_device, attempt_compute, _model_cached(model_size),
            )
            if progress_cb:
                progress_cb(0.0, f"Cargando modelo Whisper «{model_size}» en {attempt_device.upper()}…")
            model = _load_model(model_size, attempt_device, attempt_compute)
            if progress_cb:
                progress_cb(0.01, f"Transcribiendo con Whisper «{model_size}» en {attempt_device.upper()}…")
            segments, info = _run_transcription(
                model, wav_path, video_duration, language, progress_cb, cancel_check
            )
            if not segments:
                raise TranscriptionError(
                    "Whisper no detectó voz inteligible en el audio. Comprueba que el video tenga diálogo claro."
                )
            detected_language = str(getattr(info, "language", "") or language or "es")
            probability = float(getattr(info, "language_probability", 0.0) or 0.0)
            transcript: dict[str, Any] = {
                "language": detected_language,
                "language_probability": round(probability, 4),
                "duration": round(float(video_duration), 3),
                "model": model_size,
                "device": attempt_device,
                "compute_type": attempt_compute,
                "segments": segments,
            }
            if attempt_device != device:
                note = (
                    "CUDA no estaba operativa para Faster-Whisper; se completó la transcripción en CPU "
                    f"({last_error})."
                )
            return TranscriptionResult(transcript=transcript, device=attempt_device, compute_type=attempt_compute, note=note)
        except JobCancelled:
            raise
        except TranscriptionError:
            raise
        except Exception as exc:
            last_error = exc
            logger.exception("Fallo de transcripción en %s/%s", attempt_device, attempt_compute)
            if attempt_device == "cuda" and len(attempts) > 1:
                # En modo automático, cualquier fallo de CUDA (librerías, VRAM, driver)
                # se reintenta en CPU; el error quedará anotado en el resultado.
                logger.warning("CUDA falló (%s); se reintenta en CPU.", exc)
                note = f"CUDA falló ({exc}); se usó CPU como alternativa."
                continue
            if attempt_device == "cuda":
                hint = (
                    " Para GPU instala las librerías CUDA de NVIDIA o cambia el dispositivo a CPU/Automático "
                    "en Configuración."
                )
                raise TranscriptionError(f"Faster-Whisper falló en GPU: {exc}.{hint}") from exc
            raise TranscriptionError(f"Faster-Whisper falló: {exc}") from exc
        finally:
            if model is not None:
                try:
                    del model
                except Exception:
                    pass
                gc.collect()
    raise TranscriptionError(f"No se pudo transcribir el audio: {last_error}")


def format_srt_time(seconds: float) -> str:
    millis = int(round(max(0.0, float(seconds)) * 1000))
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def transcript_to_srt(transcript: dict[str, Any]) -> str:
    """SRT legible de la transcripción completa (para descarga y auditoría)."""
    blocks: list[str] = []
    lines = [s for s in transcript.get("segments", []) if str(s.get("text") or "").strip()]
    for index, segment in enumerate(lines, start=1):
        start = format_srt_time(float(segment.get("start", 0.0)))
        end = format_srt_time(float(segment.get("end", 0.0)))
        text = " ".join(str(segment.get("text") or "").split())
        blocks.append(f"{index}\n{start} --> {end}\n{text}\n")
    return "\n".join(blocks)


def transcript_plain_text(transcript: dict[str, Any]) -> str:
    return "\n".join(" ".join(str(s.get("text") or "").split()) for s in transcript.get("segments", []) if s.get("text"))
