# Team SpeakEasy - IHEI Workstation

A training-ready proof-of-concept repository for SpeakEasy, an assistive communication project that explores whether silent mouth movement can be recognized from ordinary camera video and later connected to Korean speech output.

This repository does not implement a mobile application, Korean TTS output, personalized voice restoration, or direct waveform generation. It includes a local Gradio research interface with two inference modes: an AI Hub-trained BiLSTM-CTC sentence model and a personalized three-phrase DTW fallback.

## Why this implementation

AI Hub dataset No. 538 is suitable for an initial visual recognition baseline because its official structure includes MP4 video, WAV audio, JSON annotations, sentence transcripts, sentence start/end times, speaker identifiers, camera angles, and lip bounding-box information. This repository uses its video and transcript information. It starts with frontal video because that is closest to the future smartphone front-camera setting.

## System flow

```text
AI Hub video + JSON label
        |
        v
Sentence interval manifest with speaker-independent split
        |
        v
MediaPipe Face Landmarker mouth-sequence extraction
        |
        v
Normalized landmarks, mouth-crop appearance, and velocities
        |
        v
Bidirectional LSTM + CTC Korean character recognition model
        |
        v
Recognized Korean text for later TTS integration
```

## Repository layout

```text
assets/models/                  MediaPipe task model location
configs/base.yaml               Training and extraction settings
data/raw/                       AI Hub files are placed locally and never committed
data/manifests/                 Generated train, validation, and test manifests
data/features/                  Generated MediaPipe feature arrays
outputs/                        Trained checkpoints and vocabulary files
scripts/download_face_landmarker.py
scripts/make_smoke_data.py
src/speakeasy/                  Pipeline implementation
tests/                          Unit tests
```

## Web application

For the AI Hub sentence model, follow `AIHUB_DEMO.md`. Source MP4s, labels, extracted features, and trained checkpoints remain local and are excluded from Git. The configuration expects a locally trained combined Training 219 + TL10 Jamo/appearance checkpoint. Launch:

```powershell
python demo\app.py
```

The personalized mode uses locally enrolled videos and DTW templates without the neural sentence model. Record 6-8 silent frontal examples for each phrase under `data/demo_recordings/water`, `pain`, and `help`, then enroll them:

```powershell
python scripts\download_face_landmarker.py
python scripts\enroll_demo.py --phrase-id water --videos "data\demo_recordings\water\*.mp4"
python scripts\enroll_demo.py --phrase-id pain --videos "data\demo_recordings\pain\*.mp4"
python scripts\enroll_demo.py --phrase-id help --videos "data\demo_recordings\help\*.mp4"
python demo\app.py
```

Personal recordings and generated templates are Git-ignored.

## Sources

- AI Hub, 립리딩(입모양) 음성인식 데이터, Dataset No. 538: https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=538
- Google AI Edge, Face landmark detection guide for Python: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python
- PyTorch, CTCLoss documentation: https://docs.pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html
