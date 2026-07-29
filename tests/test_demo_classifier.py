from __future__ import annotations

from pathlib import Path

import numpy as np

from speakeasy.demo_classifier import (
    DemoConfig,
    DemoPhrase,
    TemplateDemoClassifier,
    dtw_distance,
    mouth_motion_energy,
    make_browser_playable_video,
    normalize_sequence,
    prepare_template,
    trim_inactive_frames,
)


def make_config(tmp_path: Path) -> DemoConfig:
    return DemoConfig(
        phrases=(
            DemoPhrase("water", "물 주세요", tmp_path / "water"),
            DemoPhrase("pain", "아파요", tmp_path / "pain"),
        ),
        landmarker_path=tmp_path / "face_landmarker.task",
        target_fps=25.0,
        max_missing_ratio=0.25,
        include_velocity=True,
        trim_energy_threshold=0.05,
        trim_padding_frames=1,
        min_active_frames=2,
        min_trimmed_frames=3,
        min_peak_energy=0.05,
        max_distance=0.5,
        min_second_best_ratio=1.1,
        min_second_best_margin=0.05,
        normalization_epsilon=1e-6,
    )


def moving_sequence(values: list[float]) -> np.ndarray:
    base = np.asarray(values, dtype=np.float32).reshape(-1, 1)
    return np.concatenate([base, base * 0.5], axis=1)


def test_dtw_identical_sequence_is_zero() -> None:
    sequence = np.asarray([[0.0, 0.0], [1.0, 1.0], [2.0, 1.0]], dtype=np.float32)
    assert dtw_distance(sequence, sequence) == 0.0


def test_motion_energy_uses_all_landmarks_without_velocity() -> None:
    sequence = np.zeros((2, 120), dtype=np.float32)
    sequence[1, 100] = 1.0

    assert mouth_motion_energy(sequence)[1] > 0.0


def test_normalize_sequence_centers_and_scales_nonconstant_columns() -> None:
    sequence = np.asarray([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]], dtype=np.float32)
    normalized = normalize_sequence(sequence)
    np.testing.assert_allclose(normalized[:, 0].mean(), 0.0, atol=1e-6)
    np.testing.assert_allclose(normalized[:, 0].std(), 1.0, atol=1e-6)
    np.testing.assert_allclose(normalized[:, 1], 0.0, atol=1e-6)


def test_trim_inactive_frames_uses_motion_energy(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    sequence = moving_sequence([0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0])
    trimmed, movement = trim_inactive_frames(sequence, config)
    assert movement["active_frames"] >= 2
    assert trimmed.shape[0] == 4


def test_prepare_template_rejects_neutral_clip(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    neutral = np.zeros((10, 2), dtype=np.float32)
    try:
        prepare_template(neutral, config)
    except ValueError as error:
        assert "insufficient mouth movement" in str(error)
    else:
        raise AssertionError("neutral enrollment clip should be rejected")


def test_classifier_accepts_best_template_and_rejects_ambiguous(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    water = moving_sequence([0.0, 0.0, 0.2, 0.7, 1.1, 1.1])
    pain = moving_sequence([0.0, 0.0, -0.2, -0.7, -1.1, -1.1])
    for phrase, sequence in [(config.phrases[0], water), (config.phrases[1], pain)]:
        template, _ = prepare_template(sequence, config)
        phrase.template_dir.mkdir(parents=True)
        np.savez_compressed(phrase.template_dir / "001.npz", sequence=template)

    prediction = TemplateDemoClassifier(config).predict(water)
    assert prediction.accepted
    assert prediction.phrase_id == "water"

    water_template = prepare_template(water, config)[0]
    np.savez_compressed(config.phrases[1].template_dir / "copy_001.npz", sequence=water_template)
    np.savez_compressed(config.phrases[1].template_dir / "copy_002.npz", sequence=water_template)
    ambiguous = TemplateDemoClassifier(config).predict(water)
    assert not ambiguous.accepted
    assert ambiguous.message == "다시 시도해 주세요"


def test_browser_preview_conversion_uses_h264(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "camera.webm"
    source.write_bytes(b"webm")
    captured: list[str] = []

    def fake_run(command, **_kwargs):
        captured.extend(command)
        Path(command[-1]).write_bytes(b"mp4")
        return type("Completed", (), {"returncode": 0, "stderr": ""})()

    monkeypatch.setattr("imageio_ffmpeg.get_ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr("speakeasy.demo_classifier.subprocess.run", fake_run)

    output = make_browser_playable_video(source)

    assert output.name == "camera_playable.mp4"
    assert "libx264" in captured
    assert "yuv420p" in captured
