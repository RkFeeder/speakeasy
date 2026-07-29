from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    import gradio as gr
except ImportError as error:  # pragma: no cover
    raise SystemExit("Gradio is not installed. Run: python -m pip install gradio") from error

try:
    import imageio_ffmpeg  # noqa: F401
except ImportError as error:  # pragma: no cover
    raise SystemExit(
        "Webcam preview support is missing for this Python interpreter. "
        "Run: .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt\n"
        "Then launch: .\\.venv\\Scripts\\python.exe demo\\app.py"
    ) from error

from speakeasy.demo_classifier import (
    TemplateDemoClassifier,
    extract_video_sequence,
    load_demo_config,
    make_browser_playable_video,
    validate_demo_assets,
)
from speakeasy.sentence_recognizer import (
    AIHubSentenceRecognizer,
    load_sentence_config,
    validate_sentence_assets,
)


CONFIG_PATH = ROOT / "configs" / "demo.yaml"
CONFIG = load_demo_config(CONFIG_PATH)
AIHUB_CONFIG_PATH = ROOT / "configs" / "aihub_demo.yaml"
AIHUB_CONFIG = load_sentence_config(AIHUB_CONFIG_PATH)
AIHUB_MODE = "AI Hub 문장 모델"
PERSONAL_MODE = "개인 맞춤형 3문장"
_sentence_recognizer: AIHubSentenceRecognizer | None = None

CSS = """
:root {
  --ink: #18201c;
  --muted: #68716c;
  --line: #d9dedb;
  --surface: #ffffff;
  --canvas: #f4f6f5;
  --accent: #087f5b;
  --accent-dark: #066649;
}
body, .gradio-container { background: var(--canvas) !important; }
.gradio-container { color: var(--ink); max-width: 1120px !important; }
.app-header {
  padding: 24px 0 18px;
  border-bottom: 1px solid var(--line);
  margin-bottom: 22px;
}
.brand-row { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
.brand-row h1 { font-size: 30px; line-height: 1.15; margin: 0; letter-spacing: 0; }
.demo-badge {
  display: inline-flex;
  align-items: center;
  min-height: 28px;
  padding: 3px 10px;
  border: 1px solid #9bc8b8;
  border-radius: 6px;
  color: #075f45;
  background: #eaf7f1;
  font-size: 13px;
  font-weight: 700;
}
.app-header p { color: var(--muted); margin: 10px 0 0; font-size: 15px; }
.phrase-list { color: var(--ink); font-weight: 600; }
.mode-row { margin-bottom: 18px; }
.workspace { gap: 24px !important; align-items: stretch; }
.video-panel, .result-panel {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 18px;
}
.video-panel video { border-radius: 6px; }
.panel-kicker {
  color: var(--muted);
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0;
  margin-bottom: 8px;
  text-transform: uppercase;
}
.result-display {
  min-height: 154px;
  display: flex;
  flex-direction: column;
  justify-content: center;
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  padding: 22px 0;
  margin-bottom: 16px;
}
.result-label { color: var(--muted); font-size: 13px; margin-bottom: 6px; }
.result-phrase { color: var(--ink); font-size: 38px; font-weight: 750; line-height: 1.25; letter-spacing: 0; }
.result-message { color: var(--muted); font-size: 16px; line-height: 1.5; }
.result-display.accepted .result-phrase { color: var(--accent-dark); }
.result-display.rejected .result-message { color: #9a3412; font-weight: 650; }
.primary { background: var(--accent) !important; border-color: var(--accent) !important; }
.primary:hover { background: var(--accent-dark) !important; }
.asset-ready, .asset-warning {
  border-radius: 6px;
  padding: 9px 12px;
  margin: 0 0 18px;
  font-size: 13px;
}
.asset-ready { background: #eaf7f1; color: #075f45; border: 1px solid #b8dfd0; }
.asset-warning { background: #fff7ed; color: #9a3412; border: 1px solid #fed7aa; }
.footer-note { color: var(--muted); font-size: 12px; margin-top: 18px; text-align: center; }
.pipeline {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  border: 1px solid var(--line);
  border-radius: 8px;
  overflow: hidden;
  margin-top: 18px;
  background: var(--surface);
}
.pipeline-step { padding: 13px 10px; border-right: 1px solid var(--line); text-align: center; }
.pipeline-step:last-child { border-right: 0; }
.pipeline-step strong { display: block; font-size: 13px; color: var(--ink); }
.pipeline-step span { display: block; font-size: 11px; color: var(--muted); margin-top: 2px; }
@media (max-width: 760px) {
  .app-header { padding-top: 16px; }
  .brand-row h1 { font-size: 26px; }
  .result-phrase { font-size: 32px; }
  .pipeline { grid-template-columns: 1fr; }
  .pipeline-step { border-right: 0; border-bottom: 1px solid var(--line); }
  .pipeline-step:last-child { border-bottom: 0; }
}
"""

HEAD = """
<script>
new MutationObserver(() => {
  document.querySelectorAll('[data-testid="toast-body"]').forEach((toast) => {
    if (toast.textContent?.includes('Video not playable')) {
      toast.closest('.toast-wrap')?.remove();
    }
  });
}).observe(document.documentElement, { childList: true, subtree: true });
</script>
"""


def _mode_status_html(mode: str) -> str:
    if mode == AIHUB_MODE:
        problems = validate_sentence_assets(AIHUB_CONFIG)
        ready_message = "AI Hub BiLSTM-CTC 체크포인트 준비 완료"
        guidance = "AIHUB_DEMO.md의 데이터 준비, 특징 추출, 학습 단계를 먼저 실행해 주세요."
    else:
        problems = validate_demo_assets(CONFIG, require_templates=True)
        ready_message = "개인 맞춤형 템플릿 준비 완료"
        guidance = "README.md의 개인 영상 등록 단계를 먼저 실행해 주세요."
    if problems:
        details = "<br>".join(html.escape(problem) for problem in problems)
        return (
            '<div class="asset-warning"><strong>이 모드는 준비가 필요합니다.</strong><br>'
            f"{html.escape(guidance)}<br>{details}</div>"
        )
    return f'<div class="asset-ready">{html.escape(ready_message)}</div>'


def _get_sentence_recognizer() -> AIHubSentenceRecognizer:
    global _sentence_recognizer
    if _sentence_recognizer is None:
        _sentence_recognizer = AIHubSentenceRecognizer(AIHUB_CONFIG)
    return _sentence_recognizer


def _result_html(phrase: str | None = None, message: str | None = None, accepted: bool = False) -> str:
    if accepted and phrase:
        return (
            '<div class="result-display accepted">'
            '<div class="result-label">인식된 문장</div>'
            f'<div class="result-phrase">{html.escape(phrase)}</div>'
            "</div>"
        )
    if message:
        return (
            '<div class="result-display rejected">'
            '<div class="result-label">분석 결과</div>'
            f'<div class="result-message">{html.escape(message)}</div>'
            "</div>"
        )
    return (
        '<div class="result-display">'
        '<div class="result-label">인식된 문장</div>'
        '<div class="result-message">영상을 녹화하거나 업로드한 뒤 분석해 주세요.</div>'
        "</div>"
    )


def analyze(mode: str, video_path: str | None) -> tuple[str, str, str, str]:
    if not video_path:
        return "대기 중", _result_html(message="영상을 먼저 녹화하거나 업로드해 주세요."), "-", "-"
    try:
        if mode == AIHUB_MODE:
            prediction = _get_sentence_recognizer().predict_video(Path(video_path))
            active_frames = int(prediction.movement.get("active_frames", 0))
            movement_status = "충분함" if active_frames >= AIHUB_CONFIG.min_active_frames else "부족함"
            result = _result_html(
                phrase=prediction.text,
                message=prediction.message,
                accepted=prediction.accepted,
            )
            return movement_status, result, prediction.quality, "BiLSTM-CTC"

        classifier = TemplateDemoClassifier(CONFIG)
        sequence = extract_video_sequence(Path(video_path), CONFIG)
        template_prediction = classifier.predict(sequence)
        movement_status = "충분함" if template_prediction.accepted or template_prediction.best_distance is not None else "부족함"
        result = _result_html(
            phrase=template_prediction.phrase_text,
            message=template_prediction.message,
            accepted=template_prediction.accepted,
        )
        quality = template_prediction.quality if template_prediction.accepted else "판정 보류"
        return movement_status, result, quality, "정규화 DTW"
    except Exception as error:
        return "준비 오류", _result_html(message=f"시연 준비를 확인해 주세요: {error}"), "-", "-"


def prepare_video(video_path: str | None):
    if not video_path:
        raise gr.Error("영상을 녹화하거나 업로드해 주세요.")
    try:
        playable_path = make_browser_playable_video(Path(video_path))
    except Exception as error:
        raise gr.Error(f"영상 준비에 실패했습니다: {error}") from error
    return (
        gr.update(visible=False),
        gr.update(value=str(playable_path), visible=True),
        str(playable_path),
        "영상 준비 완료",
        gr.update(interactive=True),
    )


def reset():
    return (
        gr.update(value=None, visible=True),
        gr.update(value=None, visible=False),
        None,
        "대기 중",
        _result_html(),
        "-",
        "-",
        gr.update(interactive=False),
    )


header = """
<header class="app-header">
  <div class="brand-row">
    <h1>SpeakEasy</h1>
    <span class="demo-badge">개인 맞춤형 제한 어휘 시연</span>
  </div>
  <p>카메라를 바라보고 세 문장 중 하나를 소리 없이 말해 주세요.</p>
</header>
"""

pipeline = """
<div class="pipeline">
  <div class="pipeline-step"><strong>무음 영상</strong><span>Webcam / MP4</span></div>
  <div class="pipeline-step"><strong>입 특징</strong><span>MediaPipe</span></div>
  <div class="pipeline-step"><strong>동작 구간</strong><span>Motion trim</span></div>
  <div class="pipeline-step"><strong>템플릿 비교</strong><span>Normalized DTW</span></div>
  <div class="pipeline-step"><strong>제한 어휘</strong><span>3 phrases</span></div>
</div>
"""

with gr.Blocks(title="SpeakEasy", css=CSS, head=HEAD, theme=gr.themes.Base()) as demo:
    gr.HTML(header)
    mode = gr.Radio(
        choices=[PERSONAL_MODE, AIHUB_MODE],
        value=PERSONAL_MODE,
        label="인식 엔진",
        elem_classes="mode-row",
    )
    mode_status = gr.HTML(_mode_status_html(PERSONAL_MODE))
    with gr.Row(elem_classes="workspace"):
        with gr.Column(scale=6, elem_classes="video-panel"):
            gr.HTML('<div class="panel-kicker">01 · 무음 영상</div>')
            recorder = gr.Video(
                label="웹캠 녹화 또는 영상 업로드",
                sources=["webcam", "upload"],
                format=None,
                height=360,
            )
            preview = gr.Video(
                label="분석할 영상",
                format=None,
                height=360,
                interactive=False,
                visible=False,
            )
            analysis_video = gr.State(None)
        with gr.Column(scale=5, elem_classes="result-panel"):
            gr.HTML('<div class="panel-kicker">02 · 분석 결과</div>')
            result = gr.HTML(_result_html())
            with gr.Row():
                movement_status = gr.Textbox(label="입 움직임", value="대기 중", interactive=False)
                quality = gr.Textbox(label="일치 품질", value="-", interactive=False)
            engine = gr.Textbox(label="인식 방식", value="-", interactive=False)
            with gr.Row():
                analyze_button = gr.Button("입 모양 분석", variant="primary", interactive=False)
                reset_button = gr.Button("다시 하기")
    gr.HTML(pipeline)
    gr.HTML('<div class="footer-note">일치 품질은 보정된 확률이 아니며, 실제 성능은 별도 테스트 데이터의 CER/WER로 평가해야 합니다.</div>')

    mode.change(_mode_status_html, inputs=mode, outputs=mode_status)
    preparation_outputs = [recorder, preview, analysis_video, movement_status, analyze_button]
    recorder.stop_recording(prepare_video, inputs=recorder, outputs=preparation_outputs)
    recorder.upload(prepare_video, inputs=recorder, outputs=preparation_outputs)
    analyze_button.click(analyze, inputs=[mode, analysis_video], outputs=[movement_status, result, quality, engine])
    reset_button.click(
        reset,
        outputs=[recorder, preview, analysis_video, movement_status, result, quality, engine, analyze_button],
    )


if __name__ == "__main__":
    demo.launch(show_error=True)
