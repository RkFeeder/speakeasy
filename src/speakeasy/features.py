from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


LIP_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 185, 40, 39, 37, 0, 267, 269, 270, 409, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415]
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263
LANDMARK_FEATURE_DIM = len(LIP_INDICES) * 3
APPEARANCE_WIDTH = 12
APPEARANCE_HEIGHT = 8
APPEARANCE_FEATURE_DIM = APPEARANCE_WIDTH * APPEARANCE_HEIGHT


def mouth_appearance_feature(
    frame: np.ndarray,
    lip_points: np.ndarray,
    crop_width: int = 32,
    crop_height: int = 16,
) -> np.ndarray:
    if frame.ndim not in (2, 3):
        raise ValueError(f"expected a grayscale or color frame, got shape {frame.shape}")
    if lip_points.shape != (len(LIP_INDICES), 2):
        raise ValueError(f"expected {len(LIP_INDICES)} lip points, got shape {lip_points.shape}")
    image_height, image_width = frame.shape[:2]
    x_values = lip_points[:, 0] * image_width
    y_values = lip_points[:, 1] * image_height
    mouth_width = float(np.ptp(x_values))
    mouth_height = float(np.ptp(y_values))
    if mouth_width < 2.0 or mouth_height < 1.0:
        raise ValueError("mouth crop is too small")
    pad_x = max(2.0, mouth_width * 0.25)
    pad_y = max(2.0, mouth_height * 0.60)
    left = max(0, int(np.floor(float(np.min(x_values)) - pad_x)))
    right = min(image_width, int(np.ceil(float(np.max(x_values)) + pad_x)))
    top = max(0, int(np.floor(float(np.min(y_values)) - pad_y)))
    bottom = min(image_height, int(np.ceil(float(np.max(y_values)) + pad_y)))
    if right - left < 2 or bottom - top < 2:
        raise ValueError("mouth crop falls outside the frame")
    crop = frame[top:bottom, left:right]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    resized = cv2.resize(gray, (crop_width, crop_height), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    normalized -= float(np.mean(normalized))
    standard_deviation = float(np.std(normalized))
    if standard_deviation > 1e-6:
        normalized /= standard_deviation
    coefficients = cv2.dct(normalized)
    return coefficients[:APPEARANCE_HEIGHT, :APPEARANCE_WIDTH].reshape(-1).astype(np.float32)


@dataclass(frozen=True)
class FeatureOutput:
    sequence: np.ndarray
    sampled_frames: int
    missing_frames: int


class MouthSequenceExtractor:
    def __init__(
        self,
        model_path: Path,
        target_fps: float = 25.0,
        max_missing_ratio: float = 0.25,
        include_velocity: bool = True,
        include_appearance: bool = False,
    ):
        import mediapipe as mp

        if not model_path.exists():
            raise FileNotFoundError(str(model_path))
        self.mp = mp
        self.target_fps = target_fps
        self.max_missing_ratio = max_missing_ratio
        self.include_velocity = include_velocity
        self.include_appearance = include_appearance
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def __enter__(self) -> "MouthSequenceExtractor":
        return self

    def __exit__(self, *_: object) -> None:
        self.landmarker.close()

    def _feature(self, landmarks: object, frame: np.ndarray | None = None) -> np.ndarray:
        points = np.asarray([[point.x, point.y, point.z] for point in landmarks], dtype=np.float32)
        left = points[LEFT_EYE_OUTER, :2]
        right = points[RIGHT_EYE_OUTER, :2]
        centre = (left + right) / 2.0
        direction = right - left
        scale = float(np.linalg.norm(direction))
        if scale <= 1e-7:
            raise ValueError("invalid face geometry")
        angle = -np.arctan2(direction[1], direction[0])
        rotation = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float32)
        lips = points[LIP_INDICES].copy()
        lips[:, :2] = ((lips[:, :2] - centre) @ rotation.T) / scale
        lips[:, 2] = lips[:, 2] / scale
        features = lips.reshape(-1)
        if self.include_appearance:
            if frame is None:
                raise ValueError("appearance features require the source frame")
            appearance = mouth_appearance_feature(frame, points[LIP_INDICES, :2])
            features = np.concatenate([features, appearance])
        return features

    def _interpolate(self, items: list[np.ndarray | None]) -> FeatureOutput:
        total = len(items)
        missing = sum(item is None for item in items)
        if total == 0 or missing == total or missing / total > self.max_missing_ratio:
            raise ValueError("insufficient detected face frames")
        width = len(next(item for item in items if item is not None))
        sequence = np.full((total, width), np.nan, dtype=np.float32)
        for index, item in enumerate(items):
            if item is not None:
                sequence[index] = item
        frame_index = np.arange(total)
        for column in range(width):
            valid = ~np.isnan(sequence[:, column])
            sequence[:, column] = np.interp(frame_index, frame_index[valid], sequence[valid, column])
        if self.include_velocity:
            velocity = np.diff(sequence[:, :LANDMARK_FEATURE_DIM], axis=0, prepend=sequence[:1, :LANDMARK_FEATURE_DIM])
            sequence = np.concatenate([sequence, velocity], axis=-1)
        return FeatureOutput(sequence=sequence.astype(np.float32), sampled_frames=total, missing_frames=missing)

    def extract(self, video_path: Path, start_time: float, end_time: float) -> FeatureOutput:
        if end_time <= start_time:
            raise ValueError("invalid interval")
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise OSError(str(video_path))
        items: list[np.ndarray | None] = []
        try:
            for timestamp in np.arange(start_time, end_time, 1.0 / self.target_fps):
                capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
                ok, frame = capture.read()
                if not ok:
                    items.append(None)
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
                output = self.landmarker.detect_for_video(image, int(timestamp * 1000.0))
                items.append(self._feature(output.face_landmarks[0], frame) if output.face_landmarks else None)
        finally:
            capture.release()
        return self._interpolate(items)

    def extract_contiguous(self, video_path: Path) -> FeatureOutput:
        """Extract a complete clip without seeking, including browser-recorded WebM."""
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise OSError(str(video_path))
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(source_fps) or source_fps <= 0.0 or source_fps > 240.0:
            source_fps = 30.0
        source_interval_ms = 1000.0 / source_fps
        target_interval_ms = 1000.0 / self.target_fps
        next_sample_ms = 0.0
        last_media_timestamp_ms = -source_interval_ms
        last_detector_timestamp_ms = -1
        frame_index = 0
        items: list[np.ndarray | None] = []
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                raw_timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                fallback_timestamp_ms = frame_index * source_interval_ms
                frame_index += 1
                if (
                    not np.isfinite(raw_timestamp_ms)
                    or raw_timestamp_ms < 0.0
                    or raw_timestamp_ms <= last_media_timestamp_ms
                ):
                    timestamp_ms = max(fallback_timestamp_ms, last_media_timestamp_ms + source_interval_ms)
                else:
                    timestamp_ms = raw_timestamp_ms
                last_media_timestamp_ms = timestamp_ms
                if timestamp_ms + 0.5 < next_sample_ms:
                    continue
                while next_sample_ms <= timestamp_ms:
                    next_sample_ms += target_interval_ms
                detector_timestamp_ms = max(last_detector_timestamp_ms + 1, int(round(timestamp_ms)))
                last_detector_timestamp_ms = detector_timestamp_ms
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
                output = self.landmarker.detect_for_video(image, detector_timestamp_ms)
                items.append(self._feature(output.face_landmarks[0], frame) if output.face_landmarks else None)
        finally:
            capture.release()
        return self._interpolate(items)
