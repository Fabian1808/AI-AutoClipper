"""Planificación del encuadre 9:16: rangos sin silencios, detección facial y trayectoria."""
from __future__ import annotations

import logging
import math
import subprocess
from dataclasses import dataclass, field

import cv2
import numpy as np

from config import MODELS_DIR
from core.utils import clamp

logger = logging.getLogger(__name__)
YUNET_MODEL_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"


@dataclass
class EditPlan:
    keep_ranges: list[tuple[float, float]]
    removed_ranges: list[tuple[float, float]] = field(default_factory=list)
    removed_seconds: float = 0.0
    original_duration: float = 0.0
    output_duration: float = 0.0


@dataclass
class FaceTrackPlan:
    tracking: bool
    crop_width: int
    points: list[tuple[float, float]] = field(default_factory=list)
    detections: int = 0
    samples: int = 0
    confidence: float = 0.0
    reason: str = ""


def _complement_ranges(start: float, end: float, removed: list[tuple[float, float]]) -> list[tuple[float, float]]:
    kept: list[tuple[float, float]] = []
    cursor = start
    for rem_start, rem_end in sorted(removed):
        rem_start = clamp(rem_start, start, end)
        rem_end = clamp(rem_end, start, end)
        if rem_end <= rem_start:
            continue
        if rem_start > cursor + 0.04:
            kept.append((round(cursor, 3), round(rem_start, 3)))
        cursor = max(cursor, rem_end)
    if end > cursor + 0.04:
        kept.append((round(cursor, 3), round(end, 3)))
    return kept


def build_keep_ranges(
    clip_start: float,
    clip_end: float,
    words: list[dict],
    *,
    enabled: bool = True,
    silence_min_duration: float = 1.0,
    pad_before: float = 0.15,
    pad_after: float = 0.12,
    max_removal_ratio: float = 0.35,
) -> EditPlan:
    """Calcula los tramos que se conservan al eliminar silencios largos.

    Solo elimina huecos entre palabras (y silencios iniciales/finales claros),
    dejando márgenes de respiración. Si se eliminaría más del `max_removal_ratio`
    del clip, conserva los silencios más cortos para no destruir el ritmo.
    """
    clip_start = max(0.0, float(clip_start))
    clip_end = max(clip_start, float(clip_end))
    original = clip_end - clip_start
    if not enabled or original <= 0:
        return EditPlan([(round(clip_start, 3), round(clip_end, 3))], [], 0.0, round(original, 3), round(original, 3))
    inside = sorted(
        (max(clip_start, float(w["start"])), min(clip_end, float(w["end"])))
        for w in words
        if float(w["end"]) > clip_start + 0.01 and float(w["start"]) < clip_end - 0.01
    )
    inside = [(a, b) for a, b in inside if b > a]
    if len(inside) < 2:
        return EditPlan([(round(clip_start, 3), round(clip_end, 3))], [], 0.0, round(original, 3), round(original, 3))

    removed: list[tuple[float, float]] = []
    lead_threshold = max(0.55, silence_min_duration * 0.7)
    first_start = inside[0][0]
    if first_start - clip_start > lead_threshold:
        cut_end = max(clip_start, first_start - pad_before)
        if cut_end - clip_start > 0.2:
            removed.append((round(clip_start, 3), round(cut_end, 3)))
    for (_prev_start, prev_end), (next_start, _next_end) in zip(inside, inside[1:]):
        gap = next_start - prev_end
        if gap > silence_min_duration:
            cut_start = prev_end + pad_after
            cut_end = next_start - pad_before
            if cut_end - cut_start > 0.15:
                removed.append((round(cut_start, 3), round(cut_end, 3)))
    last_end = inside[-1][1]
    if clip_end - last_end > lead_threshold:
        cut_start = min(clip_end, last_end + pad_after)
        if clip_end - cut_start > 0.2:
            removed.append((round(cut_start, 3), round(clip_end, 3)))

    # Fusionar rangos solapados o contiguos.
    removed.sort()
    merged: list[tuple[float, float]] = []
    for rem_start, rem_end in removed:
        if merged and rem_start <= merged[-1][1] + 0.03:
            merged[-1] = (merged[-1][0], max(merged[-1][1], rem_end))
        else:
            merged.append((rem_start, rem_end))

    max_removal = max(0.0, max_removal_ratio * original)
    total_removed = sum(b - a for a, b in merged)
    if total_removed > max_removal and max_removal > 0:
        # Descartar primero los silencios más cortos hasta respetar el límite.
        kept_for_cap: list[tuple[float, float]] = []
        running = 0.0
        for rem_start, rem_end in sorted(merged, key=lambda item: -(item[1] - item[0])):
            length = rem_end - rem_start
            if running + length <= max_removal + 1e-6:
                kept_for_cap.append((rem_start, rem_end))
                running += length
        merged = sorted(kept_for_cap)

    kept = _complement_ranges(clip_start, clip_end, merged)
    kept = [(a, b) for a, b in kept if b - a >= 0.12]
    if not kept:
        return EditPlan([(round(clip_start, 3), round(clip_end, 3))], [], 0.0, round(original, 3), round(original, 3))
    removed_seconds = round(original - sum(b - a for a, b in kept), 3)
    output_duration = round(sum(b - a for a, b in kept), 3)
    return EditPlan(kept, merged, removed_seconds, round(original, 3), output_duration)


def target_crop_width(source_width: int, source_height: int) -> int:
    """Ancho de recorte 9:16 a altura completa, par y sin superar el ancho original."""
    raw = int(round(source_height * 9 / 16))
    even = max(2, raw // 2 * 2)
    return min(source_width, even)


def _load_face_cascade():
    try:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(path)
        if cascade.empty():
            return None
        return cascade
    except Exception as exc:  # pragma: no cover
        logger.warning("No se pudo cargar el detector Haar: %s", exc)
        return None


def _load_profile_cascade():
    try:
        path = cv2.data.haarcascades + "haarcascade_profileface.xml"
        cascade = cv2.CascadeClassifier(path)
        if cascade.empty():
            return None
        return cascade
    except Exception as exc:  # pragma: no cover
        logger.warning("No se pudo cargar el detector de perfil Haar: %s", exc)
        return None


def _load_yunet_detector(width: int, height: int):
    if not YUNET_MODEL_PATH.is_file() or not hasattr(cv2, "FaceDetectorYN"):
        return None
    try:
        return cv2.FaceDetectorYN.create(
            str(YUNET_MODEL_PATH),
            "",
            (int(width), int(height)),
            score_threshold=0.6,
            nms_threshold=0.3,
            top_k=10,
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("No se pudo inicializar YuNet (%s); se usará Haar Cascade.", exc)
        return None


def _detect_face_center_fraction(cascade, gray: np.ndarray) -> float | None:
    height, width = gray.shape[:2]
    min_side = max(24, int(min(width, height) * 0.12))
    faces = cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side), flags=cv2.CASCADE_SCALE_IMAGE
    )
    if faces is None or len(faces) == 0:
        return None
    # Rostro dominante: mayor área; en empate, el más centrado.
    best = max(faces, key=lambda box: (int(box[2]) * int(box[3]), -abs((box[0] + box[2] / 2) - width / 2)))
    x, _y, w, _h = best
    return clamp((x + w / 2) / max(1, width), 0.0, 1.0)


def _detect_profile_center_fraction(profile_cascade, gray: np.ndarray) -> float | None:
    if profile_cascade is None:
        return None
    height, width = gray.shape[:2]
    min_side = max(24, int(min(width, height) * 0.12))
    candidates: list[tuple[float, float]] = []
    for flipped, image in ((False, gray), (True, cv2.flip(gray, 1))):
        faces = profile_cascade.detectMultiScale(
            image, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side), flags=cv2.CASCADE_SCALE_IMAGE
        )
        if faces is None or len(faces) == 0:
            continue
        for x, _y, w, h in faces:
            cx = (x + w / 2) / max(1, width)
            if flipped:
                cx = 1.0 - cx
            candidates.append((float(w * h), clamp(cx, 0.0, 1.0)))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item[0], abs(item[1] - 0.5)))
    return candidates[0][1]


def _detect_face_yunet_fraction(detector, frame: np.ndarray) -> float | None:
    height, width = frame.shape[:2]
    detector.setInputSize((int(width), int(height)))
    _ok, faces = detector.detect(frame)
    if faces is None or len(faces) == 0:
        return None
    # Cada fila de YuNet: [x, y, w, h, ..., score]. Priorizar área ponderada por confianza.
    best = max(faces, key=lambda row: (float(row[2]) * float(row[3]) * float(row[-1])))
    x, _y, w = float(best[0]), float(best[1]), float(best[2])
    return clamp((x + w / 2.0) / max(1.0, float(width)), 0.0, 1.0)


def plan_face_tracking(
    video_path: str,
    *,
    keep_ranges: list[tuple[float, float]],
    output_duration: float,
    source_width: int,
    source_height: int,
    source_fps: float = 30.0,
    sample_fps: float = 2.0,
    cancel_check=None,
) -> FaceTrackPlan:
    """Detecta rostros en fotogramas muestreados y construye una trayectoria suavizada en x.

    Usa YuNet (OpenCV DNN) cuando está disponible el modelo ONNX en `storage/models/`,
    y si no, Haar Cascade frontal + perfil. Muestrea fotogramas reducidos (480 px de ancho)
    vía FFmpeg para no cargar el video completo en memoria.
    """
    crop_w = target_crop_width(source_width, source_height)
    target_w = 480
    target_h = max(2, int(round(target_w * source_height / max(1, source_width) / 2)) * 2)
    yunet = _load_yunet_detector(target_w, target_h)
    cascade = None if yunet is not None else _load_face_cascade()
    profile_cascade = None if yunet is not None else _load_profile_cascade()
    detector_label = "YuNet" if yunet is not None else "Haar"
    if yunet is None and cascade is None:
        return FaceTrackPlan(False, crop_w, reason="detector Haar no disponible")
    if crop_w >= source_width - 2:
        return FaceTrackPlan(False, crop_w, reason="el video ya es prácticamente vertical")

    frame_bytes = target_w * target_h * 3
    raw_detections: list[tuple[float, float | None]] = []
    sample_fps = clamp(float(sample_fps), 0.5, 6.0)
    cumulative_offset = 0.0
    samples_planned = 0
    for range_start, range_end in keep_ranges:
        duration = max(0.0, range_end - range_start)
        if duration <= 0.05:
            continue
        cmd = [
            "ffmpeg", "-v", "error", "-nostdin", "-ss", f"{range_start:.3f}", "-t", f"{duration:.3f}",
            "-i", video_path, "-an", "-vf", f"fps={sample_fps},scale={target_w}:{target_h}:flags=fast_bilinear",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        except Exception as exc:
            logger.warning("No se pudo muestrear video para rostros: %s", exc)
            return FaceTrackPlan(False, crop_w, reason=f"no se pudo muestrear el video: {exc}")
        try:
            sample_index = 0
            while True:
                if cancel_check and cancel_check():
                    # Cerrar el pipe antes de terminar: si FFmpeg está bloqueado escribiendo
                    # fotogramas, el cierre lo desbloquea y la cancelación es inmediata.
                    try:
                        if proc.stdout:
                            proc.stdout.close()
                    except Exception:
                        pass
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2)
                    raise RuntimeError("cancelado")
                buffer = proc.stdout.read(frame_bytes) if proc.stdout else b""
                if len(buffer) < frame_bytes:
                    break
                frame = np.frombuffer(buffer, dtype=np.uint8).reshape((target_h, target_w, 3))
                if yunet is not None:
                    fraction = _detect_face_yunet_fraction(yunet, frame)
                else:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    fraction = _detect_face_center_fraction(cascade, gray)
                    if fraction is None and profile_cascade is not None:
                        fraction = _detect_profile_center_fraction(profile_cascade, gray)
                center = None if fraction is None else fraction * source_width
                out_time = clamp(cumulative_offset + sample_index / sample_fps, 0.0, max(0.0, output_duration))
                raw_detections.append((out_time, center))
                sample_index += 1
                samples_planned += 1
        finally:
            try:
                proc.stdout.close()  # type: ignore[union-attr]
            except Exception:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        cumulative_offset += duration

    if not raw_detections:
        return FaceTrackPlan(False, crop_w, reason="no se obtuvieron muestras de video")
    detections = sum(1 for _, center in raw_detections if center is not None)
    total = len(raw_detections)
    confidence = detections / max(1, total)
    if detections < 2 or confidence < 0.30:
        return FaceTrackPlan(
            False, crop_w, detections=detections, samples=total, confidence=confidence,
            reason=f"rostros insuficientes con {detector_label} ({detections}/{total} muestras, {confidence:.0%})",
        )

    # Rellenar muestras sin detección (interpolación con la detección más cercana).
    known = [(t, x) for t, x in raw_detections if x is not None]
    filled: list[tuple[float, float]] = []
    for t, x in raw_detections:
        if x is None:
            nearest = min(known, key=lambda item: abs(item[0] - t))
            x = nearest[1]
        filled.append((t, float(x)))

    half_low = crop_w / 2.0
    half_high = source_width - crop_w / 2.0
    smoothed: list[tuple[float, float]] = []
    window = 2  # media móvil de ±2 muestras (±1 s con 2 fps)
    for index, (t, _x) in enumerate(filled):
        lo, hi = max(0, index - window), min(len(filled), index + window + 1)
        weights = []
        values = []
        for j in range(lo, hi):
            weight = math.exp(-abs(j - index) / 2.0)
            weights.append(weight)
            values.append(filled[j][1])
        mean = sum(v * w for v, w in zip(values, weights)) / sum(weights)
        # Suavizado exponencial extra para evitar movimientos bruscos de cámara.
        if smoothed:
            mean = 0.55 * smoothed[-1][1] + 0.45 * mean
        smoothed.append((t, clamp(mean, half_low, half_high)))

    points: list[tuple[float, float]] = []
    for t, x in smoothed:
        if points and t <= points[-1][0] + 0.02:
            points[-1] = (points[-1][0], x)
        else:
            points.append((round(t, 3), round(x, 2)))
    if not points:
        return FaceTrackPlan(False, crop_w, detections=detections, samples=total, confidence=confidence, reason="trayectoria vacía")
    if points[0][0] > 0.02:
        points.insert(0, (0.0, points[0][1]))
    if output_duration > points[-1][0] + 0.02:
        points.append((round(output_duration, 3), points[-1][1]))
    if len(points) == 1:
        points.append((round(max(0.05, output_duration), 3), points[0][1]))
    points = _simplify_points(points, tolerance=1.0)
    return FaceTrackPlan(
        True, crop_w, points=points, detections=detections, samples=total, confidence=round(confidence, 3),
        reason=f"seguimiento facial ({detector_label}) con {detections}/{total} detecciones ({confidence:.0%})",
    )


def _simplify_points(points: list[tuple[float, float]], tolerance: float = 1.0) -> list[tuple[float, float]]:
    if len(points) <= 3:
        return points
    result: list[tuple[float, float]] = [points[0]]
    for index in range(1, len(points) - 1):
        prev_x = result[-1][1]
        curr_x = points[index][1]
        next_x = points[index + 1][1]
        if abs(curr_x - prev_x) <= tolerance and abs(next_x - curr_x) <= tolerance:
            continue
        result.append(points[index])
    result.append(points[-1])
    return result


def build_piecewise_x_expression(points: list[tuple[float, float]]) -> str:
    """Expresión FFmpeg `x(t)` con interpolación lineal por tramos."""
    if not points:
        return "0"
    if len(points) == 1:
        return f"{points[0][1]:.2f}"
    t0, x0 = points[0]
    first_expr = f"{x0:.2f}"
    intervals: list[str] = []
    for (ta, xa), (tb, xb) in zip(points, points[1:]):
        dt = max(1e-4, tb - ta)
        slope = (xb - xa) / dt
        intervals.append(f"({xa:.2f}+({slope:.4f})*(t-{ta:.3f}))")
    expr = intervals[-1]
    for index in range(len(intervals) - 2, -1, -1):
        t_next = points[index + 1][0]
        expr = f"if(lt(t,{t_next:.3f}),{intervals[index]},{expr})"
    if t0 > 0.02:
        expr = f"if(lt(t,{t0:.3f}),{first_expr},{expr})"
    return expr
