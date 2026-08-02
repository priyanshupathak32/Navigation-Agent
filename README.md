# Multimodal Assistive Navigation Agent

A real-time assistive navigation system that combines object detection,
hazard scoring, scene understanding, and voice interaction — built to
explore how multiple on-device AI models (vision, language, and speech)
can be composed into one coherent, low-latency pipeline running entirely
on a Mac M1.

## Overview

The system watches a live camera feed, tracks and scores nearby objects
for hazard level, periodically generates natural-language scene
descriptions using a vision-language model, and answers spoken questions
about the environment using retrieval-augmented generation — speaking
the answer back aloud.

```
 Camera ──▶ YOLOv8n + ByteTrack ──▶ Hazard Scorer ──▶ Alert (beep)
                    │                                      │
                    ▼                                      ▼
             Frame (on threshold /            Scene Description
             periodic interval)                  (Moondream2)
                    │                                      │
                    ▼                                      ▼
            SceneDescriber (VLM) ─────────────▶ FAISS Knowledge Base
                                                            ▲
 Mic ──▶ Push-to-talk ──▶ Whisper (STT) ──▶ RAG Query ──────┘
                                                │
                                                ▼
                                          gTTS (spoken answer)
```

## Pipeline Stages

| Stage | Module | What it does |
|---|---|---|
| Detection & Tracking | `detection/`, `tracking/track.py` | YOLOv8n detects objects per frame; ByteTrack (via `model.track()`) assigns persistent IDs across frames |
| Hazard Scoring | `hazard/scorer.py` | Estimates real-world distance from bounding-box width and a focal-length model, then combines it with a per-class danger weight into a scene-level score |
| Scene Description | `vision/describer.py` | Moondream2 (vision-language model, MPS-accelerated) generates a natural-language description of the current frame — triggered either by a hazard alert or on a fixed periodic interval |
| Voice Input | `voice/listener.py` | Push-to-talk (hold spacebar) audio capture, transcribed locally with Whisper (`base` model) |
| Knowledge Retrieval | `rag/store.py`, `rag/query_engine.py` | Scene descriptions are embedded (`sentence-transformers`) and indexed in FAISS; a voice query is embedded and matched against the most similar recent description |
| Voice Output | `tts/speaker.py` | The retrieved answer is synthesized with gTTS and played back |

## Why these design choices

- **Extractive, not generative, RAG.** Moondream2 is vision-only — there's
  no separate text-generation model in the stack to paraphrase retrieved
  context. Rather than bolt on another LLM, the query engine returns the
  most semantically relevant recent scene description directly. This
  keeps the pipeline small and fully local/offline except for TTS.
- **Periodic + hazard-triggered description, decoupled.** Scene
  descriptions originally only fired when the hazard score crossed a
  danger threshold — but that meant voice queries could hit an empty
  knowledge base if nothing hazardous had occurred yet. A separate
  fixed-interval trigger guarantees the RAG store always has recent
  context, independent of the alert logic.
- **Push-to-talk over wake-word.** Simpler, no false-trigger risk, and
  avoids needing an always-on wake-word model competing for the same
  M1 GPU/CPU budget as YOLO + Moondream + Whisper.
- **FAISS `IndexFlatL2` over a hosted vector DB.** The knowledge base is
  small (a rolling window of recent descriptions, capped at 200 entries)
  and ephemeral per session — an in-memory flat index is simpler and
  faster than standing up external infrastructure for this scale.
- **Threaded, queue-based workers throughout.** Moondream inference
  (~7s on M1) and Whisper transcription both run in dedicated background
  threads with `maxsize=1` queues, so slow model calls never block the
  real-time detection/tracking loop — a stale in-flight request is
  dropped rather than backing up.

## Project Structure

```
Navigation-Agent/
├── main.py                # Entry point — wires tracking, voice, RAG, TTS together
├── config.py               # All tuneable parameters
├── tracking/
│   └── track.py            # Detection + tracking + hazard + description triggers
├── hazard/
│   └── scorer.py            # Distance estimation + hazard scoring
├── vision/
│   └── describer.py         # Moondream2 scene description
├── voice/
│   └── listener.py          # Push-to-talk capture + Whisper transcription
├── rag/
│   ├── store.py              # FAISS-backed rolling knowledge base
│   └── query_engine.py       # Retrieval logic for voice queries
├── tts/
│   └── speaker.py            # gTTS speech synthesis + playback
├── detection/
│   └── detect.py             # Phase 1 static detection (reference/original prototype)
├── requirements.txt
└── assets/                  # Local test media (gitignored)
```

## Setup

```bash
git clone https://github.com/<your-username>/Navigation-Agent.git
cd Navigation-Agent
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

macOS permissions required:
- **Camera** — System Settings → Privacy & Security → Camera → enable your terminal
- **Microphone** — System Settings → Privacy & Security → Microphone → enable your terminal
- **Accessibility** (for push-to-talk key capture) — System Settings → Privacy & Security → Accessibility → enable your terminal

## Usage

```bash
python main.py
```

- Press `q` in the video window to quit.
- Hold **spacebar** to ask a question about your surroundings out loud; release to submit. The answer is spoken back automatically.
- To run on a video file instead of a live webcam, set `CAMERA_SOURCE = "assets/test.mp4"` in `config.py`.

## Configuration

All parameters live in `config.py` — no magic numbers in source files.

| Parameter | Default | Description |
|---|---|---|
| `FOCAL_LENGTH` | 615 | Camera focal length in pixels (recalibrate per camera) |
| `ALERT_THRESHOLD` | 5.0 | Scene score that triggers an audio alert + hazard-driven description |
| `PERIODIC_DESCRIPTION_INTERVAL` | 8.0 | Seconds between scene descriptions when no hazard alert has fired |
| `CAMERA_SOURCE` | 0 | Webcam index or video path |
| `DANGER_SCORES` | car:8, person:2, bicycle:3 | Per-class base danger weight |
| `MIN_CONFIDENCE` | 0.25 | Minimum detection confidence to consider an object |

## Environment Notes

Built and tested on Apple Silicon (M1) with conda-managed Python 3.12. A
few pins exist for compatibility reasons documented inline in
`requirements.txt`:
- `transformers<4.50.0` — 4.50+ changes `generate()` behavior in a way
  that breaks the Moondream2 (`PhiForCausalLM`) integration
- `numpy<2.0` — required for `scipy`/`scikit-learn` compatibility with
  the pinned `transformers` version
- Moondream2 is pinned to the `2024-08-26` revision — later revisions
  require `pyvips`, which conflicts with Anaconda's `libgio` on macOS

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT