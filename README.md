# Team SpeakEasy - IHEI Workstation

A training-ready proof-of-concept repository for SpeakEasy, an assistive communication project that explores whether silent mouth movement can be recognized from ordinary camera video and later connected to Korean speech output.

This repository does not implement a mobile application, user interface, Korean TTS output, personalized voice restoration, or direct waveform generation.

## Why this implementation

KAIST's *Let There Be Sound: Reconstructing High Quality Speech from Silent Videos* demonstrates the long-term potential of converting silent lip video into speech. Direct speech reconstruction requires video encoders, acoustic feature prediction, spectrogram refinement, neural vocoding, extensive paired audio-video training, and considerable computing resources. For a one-semester PoC, SpeakEasy narrows the technical target to visual speech recognition from mouth motion, with speech synthesis reserved for a later integration step.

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
Normalized landmark coordinates and frame-to-frame velocities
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

## Sources

- AI Hub, 립리딩(입모양) 음성인식 데이터, Dataset No. 538: https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=538
- Google AI Edge, Face landmark detection guide for Python: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python
- PyTorch, CTCLoss documentation: https://docs.pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html
- Ji-Hoon Kim, Jaehun Kim, and Joon Son Chung, *Let There Be Sound: Reconstructing High Quality Speech from Silent Videos*, AAAI 2024.
