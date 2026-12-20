# persian-voice-clone

**Clone your own voice in Persian (Farsi) on your Mac: compare open-source TTS models, use a local web studio, and produce full mastered podcast episodes on Apple Silicon.**

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Platform: macOS Apple Silicon](https://img.shields.io/badge/platform-macOS%20(Apple%20Silicon)-lightgrey?logo=apple)
![Language: Python](https://img.shields.io/badge/language-Python-3776AB?logo=python&logoColor=white)

## خلاصهٔ فارسی

<div dir="rtl">

این پروژه برای **کلون کردن صدای خودت به زبان فارسی، به‌صورت لوکال روی مک‌های Apple Silicon** ساخته شده است. سه مدل اوپن‌سورس را پشتیبانی می‌کند:

- **OmniVoice (MLX)**
- **Chatterbox Persian Expressive V2.5**
- **Higgs Audio v3 (4B، MLX)**

با این پروژه می‌توانی:

- با اسکریپت `compare.sh` خروجی مدل‌ها را کنار هم مقایسه کنی،
- با استودیوی وب لوکال (`start_ui.sh`) صدایت را ضبط کنی و متن فارسی را با صدای خودت بسازی،
- با `produce_episode.py` یک اپیزود کامل پادکست را به‌صورت MP3 مسترشده (‎-16 LUFS) تولید کنی.

یک فایل صدای تمیز **۸ تا ۱۲ ثانیه‌ای** از صدای خودت کافی است. قبل از استفادهٔ تجاری، لایسنس هر مدل را بررسی کن (بخش [Model licenses](#model-licenses)). از صدای دیگران فقط با اجازهٔ خودشان استفاده کن.

</div>

---

## Table of contents

- [Overview](#overview)
- [Features](#features)
- [Supported models](#supported-models)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
  - [1. Quick comparison (`compare.sh`)](#1-quick-comparison-comparesh)
  - [2. Running each model on its own](#2-running-each-model-on-its-own)
  - [3. Local web studio](#3-local-web-studio)
  - [4. Producing a full podcast episode](#4-producing-a-full-podcast-episode)
  - [5. Fetching a YouTube transcript](#5-fetching-a-youtube-transcript)
- [Tuning tips](#tuning-tips)
- [Studio HTTP API](#studio-http-api)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Privacy and responsible use](#privacy-and-responsible-use)
- [Model licenses](#model-licenses)
- [License](#license)

---

## Overview

This repository is a toolkit for **zero-shot Persian voice cloning** that runs locally on Apple Silicon Macs. From a short reference recording of your voice, it synthesizes Persian text in that voice with up to three open-source models. All of them run on your Mac. Most of the inference uses Apple's [MLX](https://github.com/ml-explore/mlx) framework through [`mlx-audio`](https://github.com/Blaizzy/mlx-audio).

It is aimed at Persian podcasters and YouTubers who want to compare models and then produce long-form narration.

> **Responsible use:** clone only your own voice, or a voice you have explicit written consent to use, and label AI-generated audio. See [Privacy and responsible use](#privacy-and-responsible-use).

---

## Features

- **Three Persian-capable TTS models**: OmniVoice, Chatterbox Persian Expressive V2.5 (PyTorch or converted to MLX), and Higgs Audio v3 4B.
- **Persian text normalization**:
  - unifies Arabic letters (`ي` → `ی`, `ك` → `ک`, `ة` → `ه`),
  - converts Persian/Arabic digits, and spells numbers out as Persian words when [`num2fawords`](https://pypi.org/project/num2fawords/) is installed,
  - cleans up whitespace.
- **Smart chunking**: long text is split at paragraph, sentence (`. ! ؟ ? ؛`) and clause (`،`) boundaries into chunks the models handle well. Chunks are then joined with:
  - silence trimming and short fades,
  - longer pauses between paragraphs,
  - peak normalization.
- **Expressive Chatterbox delivery**: the `exaggeration` value is raised a little for sentences that end in `!` or `؟`.
- **Persian fixes for Chatterbox**: handles Persian punctuation (`؟`, `؛`), and the PyTorch path relaxes an over-eager repetition cutoff (see [Troubleshooting](#troubleshooting)).
- **More reliable Higgs output**: each chunk is generated up to 3 times, and the take with the most plausible speaking rate is kept.
- **One-command comparison** (`compare.sh`): converts your reference recording with `ffmpeg` and renders the same text with OmniVoice and Chatterbox (MLX).
- **Local web studio** (FastAPI + a Persian right-to-left UI):
  - record from the microphone or upload a file,
  - manage saved voices,
  - generate with Chatterbox, Higgs or both,
  - live logs, cancel button, history of the last 40 jobs, and a speed figure (real-time factor) for each result.
- **Podcast episode producer**:
  - renders a long script with Higgs Audio v3,
  - saves each chunk as it finishes, so an interrupted run can resume,
  - masters the result to a 192 kbps MP3 at −16 LUFS (high-pass filter, gentle compression, loudness normalization).
- **YouTube transcript fetcher**: downloads a video's metadata and English transcript, as a starting point for a Persian script.

---

## Supported models

| Model | Weights used | Backend | Script |
| --- | --- | --- | --- |
| **OmniVoice** | `mlx-community/OmniVoice-bfloat16` (or `mlx-community/OmniVoice-8bit`) | MLX | `test_omnivoice.py` |
| **Chatterbox Persian Expressive V2.5** | `ramin-mahmoodi/Chatterbox-Persian-Expressive` (`t3_fa_expressive.safetensors`) + base assets from `ResembleAI/chatterbox` | PyTorch (MPS/CPU) | `test_chatterbox.py` |
| **Chatterbox Persian Expressive V2.5 (MLX)** | Same weights, converted locally to `models/chatterbox-fa-mlx/` | MLX | `test_chatterbox_mlx.py` |
| **Higgs Audio v3 4B** | `whitelabel/mlx-q6-higgs-tts-3-4b` (6-bit MLX) | MLX | `test_higgs.py` |

Weights are downloaded from the Hugging Face Hub on first use and cached in `~/.cache/huggingface/hub`.

---

## How it works

```text
  your voice (m4a / mp3 / wav / webm, 8–12 s)
                 │
                 ▼  ffmpeg → mono, 24 kHz, 16-bit WAV (≤ 12 s in compare.sh, ≤ 15 s in the studio)
        reference WAV  (+ optional exact transcript)
                 │
  Persian text ──┼──▶ normalize_fa()  → unify letters, numbers → words
                 │         │
                 │         ▼
                 │    chunk by paragraph / sentence / clause
                 │         │
                 ▼         ▼
   ┌──────────────┬──────────────────────────┬──────────────────┐
   │  OmniVoice   │  Chatterbox Persian V2.5 │  Higgs Audio v3  │
   │  (MLX)       │  (MLX, or PyTorch)       │  (4B, MLX)       │
   └──────┬───────┴────────────┬─────────────┴────────┬─────────┘
          └──────── trim silence, fade, pauses, peak-normalize ──┘
                                 │
                                 ▼
                 outputs/*.wav   (episodes: + mastered −16 LUFS MP3)
```

The web studio (`server.py`) does not load models into its own process. For each job it starts the matching `test_*.py` script as a subprocess and streams its logs. Jobs run **one at a time**, so the Mac's memory is not overloaded.

---

## Requirements

- A Mac with **Apple Silicon** (M1 or newer). MLX does not run on Intel Macs. The studio is designed to fit in 16 GB of RAM because it runs only one model at a time.
- **Python 3** and **ffmpeg** (with `ffprobe`), for example `brew install ffmpeg`.
- Disk space for model weights. They are cached by Hugging Face.
- Optional: a Hugging Face token in `HF_TOKEN` if you hit download limits.

The repository has no `requirements.txt`. The scripts expect **two virtual environments** in the project folder:

| Environment | Used by | Python packages (from the imports) |
| --- | --- | --- |
| `.venv-omnivoice` | `compare.sh`, `start_ui.sh`, `test_omnivoice.py`, `test_chatterbox_mlx.py`, `test_higgs.py`, `produce_episode.py`, `convert_chatterbox_mlx.py` | `mlx`, `mlx-audio` (a version that includes OmniVoice, Chatterbox and Higgs), `numpy`, `soundfile`, `fastapi`, `uvicorn`, `python-multipart`, plus `torch`, `safetensors` and `huggingface_hub` for the MLX conversion. Optional: `num2fawords` |
| `.venv-chatterbox` | `test_chatterbox.py` (PyTorch Chatterbox, used by the studio only when the MLX weights are missing) | `chatterbox-tts`, `torch`, `safetensors`, `huggingface_hub`, `numpy`, `soundfile`. Optional: `num2fawords` |

`fetch_transcript.py` also needs `youtube-transcript-api` and/or `yt-dlp`.

---

## Installation

```bash
git clone https://github.com/helloalihaji/persian-voice-clone.git
cd persian-voice-clone

# MLX environment (comparison, studio, Higgs, episode producer)
python3 -m venv .venv-omnivoice
.venv-omnivoice/bin/pip install mlx mlx-audio numpy soundfile num2fawords \
    fastapi uvicorn python-multipart torch safetensors huggingface_hub

# Optional: PyTorch Chatterbox environment
python3 -m venv .venv-chatterbox
.venv-chatterbox/bin/pip install chatterbox-tts soundfile num2fawords
```

> Versions are not pinned in this repository. If an import fails (for example `mlx_audio.tts.models.omnivoice` or `mlx_audio.tts.models.chatterbox`), upgrade `mlx-audio` to a release that includes that model.

### Convert Chatterbox Persian to MLX (needed by `compare.sh`)

`compare.sh` and the studio's fast path use the **MLX** version of Chatterbox Persian. Create it once:

```bash
.venv-omnivoice/bin/python convert_chatterbox_mlx.py
```

This downloads the Persian T3 weights and the base Chatterbox assets, and converts them to `models/chatterbox-fa-mlx/`:

- `model.safetensors` (T3 in fp16),
- `s3tokenizer/`,
- `tokenizer.json`,
- `config.json`.

---

## Usage

### 1. Quick comparison (`compare.sh`)

**Step 1.** Put a clean **8–12 second** recording of your voice in the `input/` folder. Voice Memos on iPhone or Mac works fine. Use `.m4a`, `.mp3`, `.wav`, `.ogg`, `.flac` or `.aac`, with no background noise or music.

```bash
mkdir -p input
cp ~/Downloads/my_voice.m4a input/
```

**Step 2.** Run the comparison:

```bash
./compare.sh
```

Or pass your file directly:

```bash
./compare.sh /path/to/my_voice.m4a
```

If you also give the exact transcript of the reference clip, OmniVoice gets more accurate:

```bash
./compare.sh input/my_voice.m4a sample_text.txt "the exact Persian text you said in the 10-second clip"
```

Arguments: `compare.sh [voice_file] [text_file=sample_text.txt] [reference_transcript]`.

The script:

1. converts the reference to `input/_ref_clean.wav` (mono, 24 kHz, first 12 s),
2. renders `sample_text.txt` (a short Persian podcast intro) with both models,
3. writes:
   - `outputs/omnivoice.wav`
   - `outputs/chatterbox.wav`

Listen in the terminal:

```bash
afplay outputs/omnivoice.wav
afplay outputs/chatterbox.wav
```

### 2. Running each model on its own

Every script accepts `--text "..."` or `--text-file path.txt`, plus `--voice` and `--output`.

**OmniVoice (MLX)**

```bash
.venv-omnivoice/bin/python test_omnivoice.py \
  --voice input/_ref_clean.wav \
  --text-file sample_text.txt \
  --output outputs/omnivoice.wav \
  --steps 32
```

Options:

- `--ref-text "..."`: exact transcript of the reference clip.
- `--steps`: diffusion steps. `16` is faster, `32` gives the best quality.
- `--guidance`: guidance scale, default `2.0`.
- `--model mlx-community/OmniVoice-8bit`: smaller model if RAM is tight.

**Chatterbox Persian Expressive V2.5 (MLX)**: requires the conversion step above.

```bash
.venv-omnivoice/bin/python test_chatterbox_mlx.py \
  --voice input/_ref_clean.wav \
  --text-file sample_text.txt \
  --output outputs/chatterbox.wav \
  --exaggeration 0.55
```

Options: `--temperature` (0.60), `--cfg-weight` (0.50), `--repetition-penalty` (1.6), `--seed` (42).

**Chatterbox Persian Expressive V2.5 (PyTorch)**

```bash
.venv-chatterbox/bin/python test_chatterbox.py \
  --voice input/_ref_clean.wav \
  --text-file sample_text.txt \
  --output outputs/chatterbox.wav \
  --exaggeration 0.55
```

Options:

- `--device auto|mps|cpu`. If generation fails on MPS, the script retries on the CPU.
- `--temperature`, `--cfg-weight`, `--seed`.

**Higgs Audio v3 (4B, MLX)**

```bash
.venv-omnivoice/bin/python test_higgs.py \
  --voice input/_ref_clean.wav \
  --text-file sample_text.txt \
  --output outputs/higgs.wav \
  --ref-text "exact transcript of the reference clip"
```

Options: `--temperature` (0.85), `--max-tokens` (1536), `--seed` (42), `--model`.

### 3. Local web studio

```bash
./start_ui.sh          # starts uvicorn in the background and opens the browser
./stop_ui.sh           # stops it
```

- The studio runs at **http://127.0.0.1:7865**. Set `PORT=8000 ./start_ui.sh` to use another port.
- The log is written to `outputs/studio.log` and the process ID to `outputs/.ui.pid`.

In the studio (Persian UI) you can:

1. **Add a reference voice**: record with the microphone or drop an audio file. Optionally add its exact transcript. Voices are converted to 24 kHz mono WAV (first 15 s) and saved in `voices/`.
2. **Write Persian text** and choose a model:
   - **Chatterbox V2.5**,
   - **Higgs Audio v3**,
   - or **both**, to compare them side by side.

   Adjust Chatterbox `exaggeration` (0.35–0.70) or Higgs temperature (0.50–1.20).
3. **Generate**. Progress and logs update live, and you can cancel. Results show the duration, generation time and real-time factor.
4. **History**: the last 40 jobs are saved in `outputs/history.json` and can be replayed or deleted.

The header shows whether each model's weights are already downloaded or still downloading. The studio uses the MLX version of Chatterbox when `models/chatterbox-fa-mlx/model.safetensors` exists, and the PyTorch version (`.venv-chatterbox`) otherwise.

### 4. Producing a full podcast episode

`produce_episode.py` renders a long Persian script with **Higgs Audio v3** and masters it:

```bash
mkdir -p episodes
.venv-omnivoice/bin/python produce_episode.py \
  --script episodes/my_script.txt \
  --voice voices/voice_xxxxxxxxxx.wav \
  --ref-text "exact transcript of the reference clip" \
  --out-prefix episodes/episode01
```

This produces:

- `episodes/episode01.wav`: the raw render.
- `episodes/episode01.mp3`: mastered MP3, 44.1 kHz mono, 192 kbps, −16 LUFS.
- `episodes/_chunks_episode01/chunk_XXX.wav`: per-chunk files. If you run the same command again, finished chunks are reused, so you can resume after an interruption.

Options:

- `--temperature` (0.80), `--max-chars` (220, chunk size), `--seed` (42).
- `--add-to-ui-history`: copies the MP3 into `outputs/` and adds it to the studio's history.
- `--voice-label`: the voice name shown in that history entry.

### 5. Fetching a YouTube transcript

```bash
.venv-omnivoice/bin/python fetch_transcript.py "https://www.youtube.com/watch?v=VIDEO_ID" --out-dir episodes
```

It writes:

- `episodes/<id>_meta.json`: title, channel, date, duration, chapters and description, via `yt-dlp`.
- `episodes/<id>_transcript_ts.txt`: the English transcript with timestamps.
- `episodes/<id>_transcript.txt`: the plain-text transcript.

It tries `youtube-transcript-api` first and falls back to `yt-dlp` subtitles. Translating or adapting the transcript into a Persian script is up to you. This script does not translate.

---

## Tuning tips

**Reference audio**
- Use 8–12 seconds of clean speech in a quiet room, with no music or reverb.
- Give the exact transcript (`--ref-text`, or the transcript field in the studio). It helps OmniVoice and Higgs.

**Chatterbox `exaggeration`**

| Value | Style |
| --- | --- |
| `0.35 – 0.42` | Formal / news / audiobook |
| `0.50 – 0.60` | Natural, conversational podcast (recommended) |
| `0.62 – 0.70` | Energetic / dramatic / YouTube style |

Values are clamped to 0.25–0.70.

**Writing the text**
- Write numbers as digits or words. Digits are spelled out automatically when `num2fawords` is installed.
- Use Persian punctuation (`،` `؛` `؟`) and paragraph breaks. They control chunking and pause lengths.
- Diacritics (اِعراب) are kept, which can help with pronunciation.

---

## Studio HTTP API

The FastAPI backend (`server.py`) exposes:

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Studio UI (`ui/index.html`, static files under `/static`) |
| `GET` | `/api/status` | Whether each model's weights are ready or downloading, and the active job |
| `GET` / `POST` | `/api/voices` | List voices / upload a voice (`file`, `name`, `ref_text` form fields) |
| `DELETE` | `/api/voices/{id}` | Delete a voice |
| `POST` | `/api/generate` | JSON body `{voice_id, text, mode, exaggeration, higgs_temp, omni_steps, ref_text}`. `mode` is `chatterbox`, `higgs`, `both` or `omnivoice` (the last one is API-only). Returns `{job_id}` |
| `GET` | `/api/jobs/{id}` | Job state, logs and results |
| `POST` | `/api/jobs/{id}/cancel` | Cancel a job |
| `GET` / `DELETE` | `/api/history`, `/api/history/{id}` | List / delete history entries (deleting also removes their audio files) |
| `GET` | `/audio/voices/*`, `/audio/outputs/*` | Saved voices and generated audio |

---

## Project structure

```text
persian-voice-clone/
├── compare.sh                # One-command OmniVoice vs. Chatterbox (MLX) comparison
├── sample_text.txt           # Sample Persian podcast intro text
├── test_omnivoice.py         # OmniVoice (MLX) voice cloning
├── test_chatterbox.py        # Chatterbox Persian V2.5 (PyTorch, MPS/CPU)
├── persian_tts_engine.py     # PyTorch Chatterbox loader, Persian normalization, chunking, runtime patches
├── convert_chatterbox_mlx.py # Converts Chatterbox Persian weights to MLX → models/chatterbox-fa-mlx/
├── test_chatterbox_mlx.py    # Chatterbox Persian V2.5 (MLX)
├── test_higgs.py             # Higgs Audio v3 4B (MLX) voice cloning
├── produce_episode.py        # Full episode render (Higgs) + mastered −16 LUFS MP3
├── fetch_transcript.py       # YouTube metadata + English transcript
├── server.py                 # FastAPI studio backend (job queue, voices, history)
├── start_ui.sh / stop_ui.sh  # Start / stop the studio
└── ui/                       # Studio front end (index.html, styles.css, app.js)
```

These folders are created at runtime and are git-ignored:

- `input/`, `voices/`, `outputs/`, `episodes/`: your recordings and generated audio,
- `models/`: converted MLX weights,
- `.venv-*`: the virtual environments.

---

## Troubleshooting

- **`MLX weights not found at .../models/chatterbox-fa-mlx`**: run `.venv-omnivoice/bin/python convert_chatterbox_mlx.py` first.
- **`فایل صدای مرجع پیدا نشد!` (reference audio not found) from `compare.sh`**: put an audio file in `input/`, or pass its path as the first argument.
- **`ffmpeg: command not found`**: install it with `brew install ffmpeg`. The studio also needs `ffprobe`.
- **The studio does not start**: check `outputs/studio.log`. Make sure `.venv-omnivoice/bin/uvicorn` exists and `python-multipart` is installed (it is needed for voice uploads).
- **Out of memory**: use `--model mlx-community/OmniVoice-8bit` or fewer `--steps`, and close other heavy apps. The studio already runs only one model at a time.
- **The first run is slow**: model weights are being downloaded. The studio header shows the download status.
- **Chatterbox PyTorch cuts sentences short**: `persian_tts_engine.py` patches the installed `chatterbox` package's `alignment_stream_analyzer.py` file on disk the first time it runs. It relaxes the repetition cutoff from 2 to 6 repeated tokens. To undo it, reinstall the package in `.venv-chatterbox`.

---

## Privacy and responsible use

**What stays local**
- All synthesis runs on your Mac.
- Your recordings and outputs stay in `input/`, `voices/`, `outputs/` and `episodes/`.
- The studio binds to `127.0.0.1` only and has no authentication, so don't expose it to a network.

**What uses the network**
- Downloading model weights from Hugging Face.
- Loading the Vazirmatn web font from Google Fonts in the studio UI.
- `fetch_transcript.py`, which contacts YouTube.

**Consent**
- Only clone your own voice, or a voice whose owner has given explicit written consent.
- Respect the copyright of any transcript or text you re-voice; `fetch_transcript.py` is meant for your own content or content you have rights to.
- Label synthetic audio where appropriate.
- Follow the rules of the platforms you publish on.

---

## Model licenses

This repository's **code** is MIT licensed. The **model weights** it downloads are **not** part of this repository and have their own licenses. Check each model card before commercial use. As of December 2026:

| Model | License (from the Hugging Face model card, checked December 2026) |
| --- | --- |
| OmniVoice (`mlx-community/OmniVoice-8bit` / `-bfloat16`) | **Apache-2.0** on the MLX conversion's card. The original `k2-fsa/OmniVoice` card states no license, so check it before commercial use. |
| Chatterbox Persian Expressive V2.5 (`ramin-mahmoodi/Chatterbox-Persian-Expressive`) | **MIT** |
| Chatterbox base assets (`ResembleAI/chatterbox`) | **MIT** |
| Higgs Audio v3 4B (`whitelabel/mlx-q6-higgs-tts-3-4b`, by Boson AI) | **Boson Higgs TTS 3 Research and Non-Commercial License**. Its *Creator Use Grant* allows publishing and monetizing creative content (podcasts, videos, audiobooks) on channels you own, **if every published piece visibly credits "Boson AI's Higgs Audio"** in the audio or its description. Hosting the model for others, offering it as a service, or other commercial use needs a separate license from Boson AI. |

This table is a summary, not legal advice. Licenses can change, so read the model card before you publish anything.

Third-party tools such as `ffmpeg`, `yt-dlp` and `youtube-transcript-api` have their own licenses too. Downloading YouTube content is subject to YouTube's Terms of Service.

---

## License

MIT — see [LICENSE](LICENSE). This applies to the code in this repository only. See [Model licenses](#model-licenses) for the model weights.
