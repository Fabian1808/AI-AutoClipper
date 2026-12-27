"""Pruebas de seguimiento facial: carga del detector Haar y trayectoria suavizada."""
from __future__ import annotations

import pytest

from core import frame_planner
from core.frame_planner import _load_face_cascade, plan_face_tracking

from conftest import requires_ffmpeg


def test_real_haar_cascade_loads_from_pinned_opencv():
    """Con OpenCV 4.14 (fijado en requirements) el detector Haar y sus datos están disponibles."""
    cascade = _load_face_cascade()
    assert cascade is not None
    assert not cascade.empty()


@requires_ffmpeg
def test_plan_face_tracking_builds_smoothed_trajectory(monkeypatch, sample_video):
    monkeypatch.setattr(frame_planner, "_load_yunet_detector", lambda *a, **k: None)
    monkeypatch.setattr(frame_planner, "_load_face_cascade", lambda: object())
    positions = iter([0.30] * 6 + [0.72] * 40)

    def fake_detect(cascade, gray):
        assert gray.shape == (270, 480)  # fotogramas reducidos a 480 px de ancho
        return next(positions, 0.72)

    monkeypatch.setattr(frame_planner, "_detect_face_center_fraction", fake_detect)
    plan = plan_face_tracking(
        str(sample_video), keep_ranges=[(0.2, 6.2)], output_duration=6.0,
        source_width=640, source_height=360, source_fps=25.0, sample_fps=2.0,
    )
    assert plan.tracking is True
    assert plan.crop_width == 202
    assert plan.samples >= 10
    assert plan.detections == plan.samples
    assert plan.confidence == 1.0
    assert "detecciones" in plan.reason
    assert plan.points[0][0] == 0.0
    assert plan.points[-1][0] == pytest.approx(6.0, abs=0.02)
    times = [t for t, _x in plan.points]
    assert times == sorted(times) and len(set(times)) == len(times)
    half = 202 / 2.0
    assert all(half - 0.01 <= x <= 640 - half + 0.01 for _t, x in plan.points)
    # La cámara sigue el desplazamiento del rostro de izquierda a derecha, suavizado (sin saltos).
    assert 150 <= plan.points[0][1] <= 260
    assert 420 <= plan.points[-1][1] <= 520
    steps = [abs(b[1] - a[1]) for a, b in zip(plan.points, plan.points[1:])]
    assert max(steps, default=0.0) < 200


@requires_ffmpeg
def test_plan_face_tracking_rejects_too_few_detections(monkeypatch, sample_video):
    monkeypatch.setattr(frame_planner, "_load_yunet_detector", lambda *a, **k: None)
    monkeypatch.setattr(frame_planner, "_load_face_cascade", lambda: object())
    calls = {"n": 0}

    def fake_detect(cascade, gray):
        calls["n"] += 1
        return 0.42 if calls["n"] == 1 else None

    monkeypatch.setattr(frame_planner, "_detect_face_center_fraction", fake_detect)
    plan = plan_face_tracking(
        str(sample_video), keep_ranges=[(0.0, 4.0)], output_duration=4.0,
        source_width=640, source_height=360, sample_fps=2.0,
    )
    assert plan.tracking is False
    assert plan.points == []
    assert plan.detections == 1 and plan.samples >= 6
    assert 0.0 < plan.confidence < 0.3
    assert "rostros insuficientes" in plan.reason


@requires_ffmpeg
def test_plan_face_tracking_without_detector_or_vertical_video(monkeypatch, sample_video, vertical_video):
    monkeypatch.setattr(frame_planner, "_load_yunet_detector", lambda *a, **k: None)
    monkeypatch.setattr(frame_planner, "_load_face_cascade", lambda: None)
    no_detector = plan_face_tracking(
        str(sample_video), keep_ranges=[(0.0, 4.0)], output_duration=4.0, source_width=640, source_height=360,
    )
    assert no_detector.tracking is False
    assert "detector Haar no disponible" in no_detector.reason

    monkeypatch.setattr(frame_planner, "_load_face_cascade", lambda: object())
    monkeypatch.setattr(
        frame_planner, "_detect_face_center_fraction",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no debe detectar en video vertical")),
    )
    vertical = plan_face_tracking(
        str(vertical_video), keep_ranges=[(0.0, 4.0)], output_duration=4.0, source_width=360, source_height=640,
    )
    assert vertical.tracking is False
    assert "vertical" in vertical.reason


@requires_ffmpeg
def test_plan_face_tracking_respects_cancellation(monkeypatch, sample_video):
    monkeypatch.setattr(frame_planner, "_load_yunet_detector", lambda *a, **k: None)
    monkeypatch.setattr(frame_planner, "_load_face_cascade", lambda: object())
    monkeypatch.setattr(frame_planner, "_detect_face_center_fraction", lambda cascade, gray: 0.5)
    checks = {"n": 0}

    def cancel_check():
        checks["n"] += 1
        return checks["n"] > 1

    with pytest.raises(RuntimeError, match="cancelado"):
        plan_face_tracking(
            str(sample_video), keep_ranges=[(0.0, 4.0)], output_duration=4.0, source_width=640, source_height=360,
            cancel_check=cancel_check,
        )


def test_profile_cascade_loads_from_opencv():
    cascade = frame_planner._load_profile_cascade()
    assert cascade is not None
    assert not cascade.empty()


def test_yunet_detector_when_model_present():
    if not frame_planner.YUNET_MODEL_PATH.is_file():
        pytest.skip("Modelo YuNet ONNX no instalado")
    detector = frame_planner._load_yunet_detector(480, 270)
    assert detector is not None
