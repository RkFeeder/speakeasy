from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from speakeasy.aihub import normalize_annotation_payload
from speakeasy.features import LIP_INDICES, MouthSequenceExtractor
from speakeasy.metrics import evaluate_texts
from speakeasy.model import VisualSpeechCTC
from speakeasy.text import Vocabulary, normalize_text


CANVAS_WIDTH = 1280
CANVAS_HEIGHT = 720
VIDEO_BOX = (28, 82, 860, 484)
PANEL_BOX = (912, 82, 340, 484)
REGULAR_FONT = Path("C:/Windows/Fonts/malgun.ttf")
BOLD_FONT = Path("C:/Windows/Fonts/malgunbd.ttf")


def _font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    if not path.exists():
        raise FileNotFoundError(f"Required Korean font not found: {path}")
    return ImageFont.truetype(str(path), size)


def _load_sentence(label_path: Path, sentence_index: int) -> dict[str, object]:
    payload = json.loads(label_path.read_text(encoding="utf-8-sig"))
    annotation = normalize_annotation_payload(payload)
    sentences = annotation["sentence_info"]
    if not 0 <= sentence_index < len(sentences):
        raise IndexError(f"sentence index {sentence_index} is outside 0..{len(sentences) - 1}")
    sentence = sentences[sentence_index]
    return {
        "text": str(sentence["sentence_text"]),
        "start": float(sentence["start_time"]),
        "end": float(sentence["end_time"]),
        "speaker": str(annotation["speaker_info"].get("speaker_ID", "unknown")),
    }


def _model_prediction(
    sequence: np.ndarray,
    checkpoint_path: Path,
    vocabulary_path: Path,
) -> tuple[str, float, float, str, np.ndarray]:
    vocabulary = Vocabulary.load(vocabulary_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if int(checkpoint["input_dim"]) != sequence.shape[1]:
        raise ValueError(
            f"Checkpoint expects {checkpoint['input_dim']} features but analysis produced {sequence.shape[1]}"
        )
    training = checkpoint["config"]["training"]
    model = VisualSpeechCTC(
        int(checkpoint["input_dim"]),
        int(checkpoint["vocab_size"]),
        int(training["hidden_size"]),
        int(training["num_layers"]),
        float(training["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    inputs = torch.from_numpy(sequence).unsqueeze(0).to(device)
    lengths = torch.tensor([sequence.shape[0]], dtype=torch.long, device=device)
    with torch.no_grad():
        log_probabilities = model(inputs, lengths)
    path = torch.argmax(log_probabilities[:, 0, :], dim=-1)
    probabilities = log_probabilities[:, 0, :].exp()
    selected = probabilities.gather(1, path.unsqueeze(1)).squeeze(1)
    nonblank = path != vocabulary.blank_id
    token_probability = float(selected[nonblank].mean().item()) if bool(nonblank.any()) else 0.0
    blank_ratio = float((~nonblank).float().mean().item())
    token_activity = (1.0 - probabilities[:, vocabulary.blank_id]).cpu().numpy()
    return (
        vocabulary.decode_ctc(path.cpu().tolist()),
        token_probability,
        blank_ratio,
        str(device),
        token_activity,
    )


def _character_error_rate(reference: str, prediction: str) -> float:
    return evaluate_texts(
        [normalize_text(reference)],
        [normalize_text(prediction)],
    )["cer"]


def _analyze_video(
    video_path: Path,
    model_path: Path,
    start_time: float,
    end_time: float,
) -> tuple[list[np.ndarray | None], np.ndarray, np.ndarray, float, int, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Unable to open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start_frame = int(round(start_time * fps))
    end_frame = int(round(end_time * fps))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    lip_points: list[np.ndarray | None] = []
    items: list[np.ndarray | None] = []
    try:
        with MouthSequenceExtractor(
            model_path,
            target_fps=fps,
            max_missing_ratio=0.25,
            include_velocity=True,
            include_appearance=True,
        ) as extractor:
            for frame_index in range(start_frame, end_frame + 1):
                ok, frame = capture.read()
                if not ok:
                    items.append(None)
                    lip_points.append(None)
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = extractor.mp.Image(image_format=extractor.mp.ImageFormat.SRGB, data=rgb)
                result = extractor.landmarker.detect_for_video(image, int(frame_index / fps * 1000.0))
                if not result.face_landmarks:
                    items.append(None)
                    lip_points.append(None)
                    continue
                landmarks = result.face_landmarks[0]
                points = np.asarray([[point.x, point.y] for point in landmarks], dtype=np.float32)
                lip_points.append(points[LIP_INDICES])
                items.append(extractor._feature(landmarks, frame))
            output = extractor._interpolate(items)
    finally:
        capture.release()
    positions = output.sequence[:, :120]
    deltas = np.diff(positions, axis=0, prepend=positions[:1])
    energy = np.sqrt(np.mean(deltas * deltas, axis=1))
    return lip_points, output.sequence, energy, fps, width, height


def _draw_text(
    frame: np.ndarray,
    position: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    color: tuple[int, int, int],
) -> np.ndarray:
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _draw_static_text(
    canvas: np.ndarray,
    transcript: str,
    prediction: str,
    speaker: str,
    device: str,
    example_cer: float,
    overall_cer: float,
) -> np.ndarray:
    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    white = (241, 244, 246)
    muted = (153, 163, 173)
    cyan = (52, 205, 222)
    coral = (255, 118, 102)
    draw.text((28, 20), "SpeakEasy", font=_font(BOLD_FONT, 30), fill=white)
    draw.text((190, 27), "VISUAL SPEECH ANALYSIS", font=_font(BOLD_FONT, 15), fill=cyan)
    draw.text((1000, 27), "KNOWN SPEAKER | HELD-OUT VIDEO", font=_font(BOLD_FONT, 12), fill=coral)
    draw.text((932, 98), "MOUTH REGION", font=_font(BOLD_FONT, 13), fill=muted)
    draw.text((932, 275), "LIVE SIGNALS", font=_font(BOLD_FONT, 13), fill=muted)
    draw.text((932, 424), "PIPELINE", font=_font(BOLD_FONT, 13), fill=muted)
    stages = ["01  Face tracked", "02  40 lip landmarks", "03  Motion sequence", "04  BiLSTM-CTC"]
    for index, stage in enumerate(stages):
        draw.text((932, 450 + index * 25), stage, font=_font(REGULAR_FONT, 15), fill=white)
    draw.text((28, 590), "AI HUB REFERENCE TRANSCRIPT", font=_font(BOLD_FONT, 12), fill=cyan)
    draw.text((28, 612), transcript, font=_font(BOLD_FONT, 27), fill=white)
    draw.text((28, 650), "MODEL OUTPUT (UNCONSTRAINED CTC)", font=_font(BOLD_FONT, 11), fill=coral)
    draw.text((28, 669), prediction or "No stable text", font=_font(REGULAR_FONT, 19), fill=white)
    draw.text((1010, 650), f"EXAMPLE CER {example_cer:.2f}", font=_font(BOLD_FONT, 11), fill=cyan)
    draw.text((1010, 669), f"TEST CER {overall_cer:.3f} | 577 clips", font=_font(REGULAR_FONT, 11), fill=muted)
    draw.text((1010, 688), f"{speaker} | {device.upper()} | SILENT", font=_font(REGULAR_FONT, 11), fill=muted)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def _render_video(
    video_path: Path,
    output_path: Path,
    poster_path: Path,
    sentence: dict[str, object],
    lip_points: list[np.ndarray | None],
    energy: np.ndarray,
    fps: float,
    source_width: int,
    source_height: int,
    prediction: str,
    token_probability: float,
    blank_ratio: float,
    device: str,
    token_activity: np.ndarray,
    overall_cer: float,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.CAP_MSMF,
        cv2.VideoWriter_fourcc(*"H264"),
        fps,
        (CANVAS_WIDTH, CANVAS_HEIGHT),
    )
    if not writer.isOpened():
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (CANVAS_WIDTH, CANVAS_HEIGHT)
        )
    if not writer.isOpened():
        raise OSError(f"Unable to create output video: {output_path}")

    start_frame = int(round(float(sentence["start"]) * fps))
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    video_x, video_y, video_width, video_height = VIDEO_BOX
    panel_x, panel_y, panel_width, panel_height = PANEL_BOX
    energy_scale = max(float(np.percentile(energy, 95)), 1e-6)
    poster_index = len(lip_points) // 2
    written = 0
    try:
        for index in range(len(lip_points)):
            ok, source = capture.read()
            if not ok:
                break
            canvas = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), (18, 20, 24), dtype=np.uint8)
            resized = cv2.resize(source, (video_width, video_height), interpolation=cv2.INTER_AREA)
            canvas[video_y : video_y + video_height, video_x : video_x + video_width] = resized
            cv2.rectangle(canvas, (video_x, video_y), (video_x + video_width, video_y + video_height), (63, 70, 78), 1)
            cv2.rectangle(canvas, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (39, 44, 50), -1)

            points = lip_points[index]
            crop = None
            if points is not None:
                pixel_x = points[:, 0] * source_width
                pixel_y = points[:, 1] * source_height
                left = max(0, int(np.min(pixel_x) - np.ptp(pixel_x) * 0.3))
                right = min(source_width, int(np.max(pixel_x) + np.ptp(pixel_x) * 0.3))
                top = max(0, int(np.min(pixel_y) - np.ptp(pixel_y) * 0.7))
                bottom = min(source_height, int(np.max(pixel_y) + np.ptp(pixel_y) * 0.7))
                if right > left and bottom > top:
                    crop = source[top:bottom, left:right]
                for point_x, point_y in points:
                    display_x = video_x + int(point_x * video_width)
                    display_y = video_y + int(point_y * video_height)
                    cv2.circle(canvas, (display_x, display_y), 2, (65, 221, 196), -1, cv2.LINE_AA)
                cv2.rectangle(
                    canvas,
                    (video_x + int(left / source_width * video_width), video_y + int(top / source_height * video_height)),
                    (video_x + int(right / source_width * video_width), video_y + int(bottom / source_height * video_height)),
                    (52, 205, 222),
                    2,
                )
            if crop is not None and crop.size:
                preview = cv2.resize(crop, (300, 130), interpolation=cv2.INTER_CUBIC)
                canvas[125:255, 932:1232] = preview
                cv2.rectangle(canvas, (932, 125), (1232, 255), (74, 82, 91), 1)

            plot_left, plot_top, plot_width, plot_height = 932, 302, 300, 92
            cv2.rectangle(canvas, (plot_left, plot_top), (plot_left + plot_width, plot_top + plot_height), (25, 29, 34), -1)
            cv2.line(canvas, (plot_left, plot_top + plot_height), (plot_left + plot_width, plot_top + plot_height), (74, 82, 91), 1)
            if index > 0:
                plot_points = []
                for energy_index in range(index + 1):
                    x = plot_left + int(energy_index / max(1, len(energy) - 1) * plot_width)
                    y = plot_top + plot_height - int(min(1.0, energy[energy_index] / energy_scale) * (plot_height - 8))
                    plot_points.append((x, y))
                cv2.polylines(canvas, [np.asarray(plot_points, dtype=np.int32)], False, (65, 221, 196), 2, cv2.LINE_AA)
            activity_points = []
            activity_index = int(index / max(1, len(lip_points) - 1) * max(0, len(token_activity) - 1))
            for token_index in range(activity_index + 1):
                x = plot_left + int(token_index / max(1, len(token_activity) - 1) * plot_width)
                y = plot_top + plot_height - int(float(token_activity[token_index]) * (plot_height - 8))
                activity_points.append((x, y))
            if len(activity_points) > 1:
                cv2.polylines(
                    canvas,
                    [np.asarray(activity_points, dtype=np.int32)],
                    False,
                    (102, 118, 255),
                    2,
                    cv2.LINE_AA,
                )
            progress = (index + 1) / len(lip_points)
            cv2.rectangle(canvas, (28, 572), (888, 577), (48, 54, 61), -1)
            cv2.rectangle(canvas, (28, 572), (28 + int(860 * progress), 577), (255, 118, 102), -1)

            canvas = _draw_static_text(
                canvas,
                str(sentence["text"]),
                prediction,
                str(sentence["speaker"]),
                device,
                _character_error_rate(str(sentence["text"]), prediction),
                overall_cer,
            )
            meter = f"Motion {min(100, int(energy[index] / energy_scale * 100)):02d}%   CTC activity {token_activity[activity_index]:.2f}   Blank {blank_ratio:.2f}"
            canvas = _draw_text(canvas, (932, 400), meter, _font(REGULAR_FONT, 12), (175, 184, 193))
            writer.write(canvas)
            if index == poster_index:
                cv2.imwrite(str(poster_path), canvas)
            written += 1
    finally:
        capture.release()
        writer.release()
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Render an honest AI Hub lip-analysis showcase video")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--label", type=Path, required=True)
    parser.add_argument("--sentence-index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/portfolio/lip_analysis_demo.mp4"))
    parser.add_argument("--poster", type=Path, default=Path("outputs/portfolio/lip_analysis_demo_poster.png"))
    parser.add_argument("--landmarker", type=Path, default=Path("assets/models/face_landmarker.task"))
    parser.add_argument("--feature", type=Path, help="Saved 25 FPS feature NPZ used for model evaluation")
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/aihub_219_tl10_jamo_appearance_mixed/best.pt"))
    parser.add_argument("--vocabulary", type=Path, default=Path("outputs/aihub_219_tl10_jamo_appearance_mixed/vocabulary.json"))
    parser.add_argument("--overall-cer", type=float, default=0.7141708542713567)
    args = parser.parse_args()

    for path in (args.video, args.label, args.landmarker, args.checkpoint, args.vocabulary):
        if not path.exists():
            raise FileNotFoundError(path)
    sentence = _load_sentence(args.label, args.sentence_index)
    lip_points, sequence, energy, fps, source_width, source_height = _analyze_video(
        args.video, args.landmarker, float(sentence["start"]), float(sentence["end"])
    )
    model_sequence = sequence
    if args.feature is not None:
        if not args.feature.exists():
            raise FileNotFoundError(args.feature)
        with np.load(args.feature) as feature_file:
            model_sequence = np.asarray(feature_file["sequence"], dtype=np.float32)
    prediction, token_probability, blank_ratio, device, token_activity = _model_prediction(
        model_sequence, args.checkpoint, args.vocabulary
    )
    frames = _render_video(
        args.video,
        args.output,
        args.poster,
        sentence,
        lip_points,
        energy,
        fps,
        source_width,
        source_height,
        prediction,
        token_probability,
        blank_ratio,
        device,
        token_activity,
        args.overall_cer,
    )
    report = {
        "output": str(args.output),
        "poster": str(args.poster),
        "frames": frames,
        "fps": fps,
        "seconds": frames / fps,
        "reference": sentence["text"],
        "experimental_prediction": prediction,
        "display_prediction": prediction,
        "example_cer": _character_error_rate(str(sentence["text"]), prediction),
        "overall_test_cer": args.overall_cer,
        "token_probability": token_probability,
        "blank_ratio": blank_ratio,
        "visual_feature_shape": list(sequence.shape),
        "model_feature_shape": list(model_sequence.shape),
        "model_feature_source": str(args.feature) if args.feature is not None else "recomputed",
        "audio_included": False,
        "selection_disclosure": "Selected known-speaker example from a whole-video held-out test split",
    }
    report_path = args.output.with_suffix(".json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
