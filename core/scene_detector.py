"""Detección de cortes de escena con PySceneDetect (se usa para alinear encuadres y cortes)."""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from core.utils import clamp

logger = logging.getLogger(__name__)


@dataclass
class SceneDetectionResult:
    scenes: list[dict] = field(default_factory=list)
    cuts: list[float] = field(default_factory=list)
    engine: str = "pyscenedetect"
    note: str = ""


def _tc_seconds(timecode) -> float:
    """Segundos de un FrameTimecode usando la propiedad vigente `seconds` (con reserva para versiones antiguas)."""
    seconds = getattr(timecode, "seconds", None)
    if seconds is not None:
        return float(seconds)
    return float(timecode.get_seconds())


def detect_scenes(
    video_path: str,
    *,
    duration: float,
    fps: float = 30.0,
    threshold: float = 27.0,
    min_scene_seconds: float = 1.2,
    progress_cb: Callable[[float, str], None] | None = None,
) -> SceneDetectionResult:
    """Detecta escenas mediante ContentDetector. Un fallo aquí no aborta el pipeline."""
    try:
        from scenedetect import ContentDetector, SceneManager, open_video
    except Exception as exc:  # pragma: no cover
        logger.warning("PySceneDetect no disponible: %s", exc)
        return SceneDetectionResult(note=f"PySceneDetect no disponible: {exc}")

    try:
        video = open_video(video_path)
        video_fps = float(getattr(video, "frame_rate", None) or fps or 30.0)
        total_frames = int(getattr(video, "duration", None) or max(1, duration * video_fps))
        scene_manager = SceneManager()
        scene_manager.add_detector(
            ContentDetector(threshold=threshold, min_scene_len=max(1, int(round(min_scene_seconds * video_fps))))
        )
        last_progress_frame = -1
        progress_step = max(1, total_frames // 100)

        def _callback(_image, frame_timecode) -> None:
            nonlocal last_progress_frame
            if progress_cb is None:
                return
            # `frame_num`/`seconds` son las propiedades vigentes de PySceneDetect 0.7
            # (get_frames()/get_seconds() están obsoletas).
            current = int(getattr(frame_timecode, "frame_num", None) or 0)
            if current - last_progress_frame >= progress_step:
                last_progress_frame = current
                fraction = clamp(current / max(1, total_frames), 0.0, 1.0)
                progress_cb(fraction, f"Detectando escenas… {int(fraction * 100)}%")

        scene_manager.detect_scenes(video=video, show_progress=False, callback=_callback)
        scene_list = scene_manager.get_scene_list(start_in_scene=True)
        scenes: list[dict] = []
        for start_tc, end_tc in scene_list:
            start = max(0.0, _tc_seconds(start_tc))
            end = min(float(duration), _tc_seconds(end_tc))
            if end - start > 0.05:
                scenes.append({"start": round(start, 3), "end": round(end, 3), "duration": round(end - start, 3)})
        cuts = sorted({s["start"] for s in scenes if 0.1 < s["start"] < duration - 0.1})
        if progress_cb:
            progress_cb(1.0, f"{len(scenes)} escena(s) detectada(s).")
        return SceneDetectionResult(scenes=scenes, cuts=cuts)
    except Exception as exc:
        logger.warning("Detección de escenas falló para %s: %s", video_path, exc, exc_info=True)
        return SceneDetectionResult(note=f"No se pudieron detectar escenas: {exc}")
