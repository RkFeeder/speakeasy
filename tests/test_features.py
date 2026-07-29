from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from speakeasy.features import (
    APPEARANCE_FEATURE_DIM,
    LANDMARK_FEATURE_DIM,
    LIP_INDICES,
    MouthSequenceExtractor,
    mouth_appearance_feature,
)


def _lip_points() -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, len(LIP_INDICES), endpoint=False)
    return np.column_stack((0.5 + 0.12 * np.cos(angles), 0.55 + 0.05 * np.sin(angles))).astype(np.float32)


def test_mouth_appearance_feature_is_compact_and_brightness_normalized() -> None:
    horizontal = np.linspace(70, 160, 160, dtype=np.float32)
    frame = np.tile(horizontal, (100, 1)).astype(np.uint8)
    brighter = np.clip(frame.astype(np.int16) + 30, 0, 255).astype(np.uint8)

    first = mouth_appearance_feature(frame, _lip_points())
    second = mouth_appearance_feature(brighter, _lip_points())

    assert first.shape == (APPEARANCE_FEATURE_DIM,)
    assert np.isfinite(first).all()
    np.testing.assert_allclose(first, second, atol=1e-4)


def test_interpolation_adds_landmark_velocity_after_appearance() -> None:
    extractor = MouthSequenceExtractor.__new__(MouthSequenceExtractor)
    extractor.max_missing_ratio = 0.25
    extractor.include_velocity = True
    base_width = LANDMARK_FEATURE_DIM + APPEARANCE_FEATURE_DIM
    items = [
        np.zeros(base_width, dtype=np.float32),
        np.ones(base_width, dtype=np.float32),
    ]

    output = extractor._interpolate(items)

    assert output.sequence.shape == (2, base_width + LANDMARK_FEATURE_DIM)
    np.testing.assert_array_equal(output.sequence[0, base_width:], 0.0)
    np.testing.assert_array_equal(output.sequence[1, base_width:], 1.0)


def test_contiguous_extraction_handles_unreliable_webm_metadata(monkeypatch) -> None:
    frames = [np.full((2, 2, 3), value, dtype=np.uint8) for value in range(4)]
    timestamps = [0.0, 33.0, 67.0, 100.0]

    class FakeCapture:
        def __init__(self, _path: str):
            self.index = 0

        def isOpened(self) -> bool:
            return True

        def get(self, property_id: int) -> float:
            if property_id == 5:  # cv2.CAP_PROP_FPS
                return 1000.0
            if property_id == 0:  # cv2.CAP_PROP_POS_MSEC
                return timestamps[max(0, self.index - 1)]
            return 0.0

        def read(self):
            if self.index >= len(frames):
                return False, None
            frame = frames[self.index]
            self.index += 1
            return True, frame

        def release(self) -> None:
            return None

    class FakeLandmarker:
        def __init__(self):
            self.timestamps: list[int] = []

        def detect_for_video(self, _image, timestamp: int):
            self.timestamps.append(timestamp)
            return SimpleNamespace(face_landmarks=[[object()]])

    extractor = MouthSequenceExtractor.__new__(MouthSequenceExtractor)
    extractor.target_fps = 25.0
    extractor.max_missing_ratio = 0.25
    extractor.include_velocity = False
    extractor.include_appearance = False
    extractor.mp = SimpleNamespace(Image=lambda **kwargs: kwargs, ImageFormat=SimpleNamespace(SRGB="srgb"))
    extractor.landmarker = FakeLandmarker()
    extractor._feature = lambda _landmarks, frame: np.asarray([frame[0, 0, 0]], dtype=np.float32)
    monkeypatch.setattr("speakeasy.features.cv2.VideoCapture", FakeCapture)

    output = extractor.extract_contiguous("camera.webm")

    assert output.sequence[:, 0].tolist() == [0.0, 2.0, 3.0]
    assert extractor.landmarker.timestamps == [0, 67, 100]
