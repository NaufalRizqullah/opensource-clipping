<div align="center">
  <a href="https://github.com/NaufalRizqullah/opensource-clipping">
    <img src="assets/images/opensource-clipping-logo-editable.svg" alt="OpenSource Clipping" width="300">
  </a>

  <p>
    <strong>Ultimate AI Auto-Clipper &amp; Teaser Generator</strong><br>
    Turn long-form videos into cinematic short clips with AI-powered highlights, karaoke subtitles, and auto-thumbnails.<br>
    <sub>
      <a href="docs/README_ID.md"><img src="https://flagcdn.com/w40/id.png" width="16" alt="ID"> Bahasa Indonesia</a>
      &nbsp;·&nbsp;
      <a href="https://github.com/NaufalRizqullah/opensource-clipping/issues/new">🐛 Report Bug</a>
      &nbsp;·&nbsp;
      <a href="https://github.com/NaufalRizqullah/opensource-clipping/issues/new">💡 Request Feature</a>
    </sub>
  </p>
  
  <p align="center">
    <a href="https://www.star-history.com/naufalrizqullah/opensource-clipping">
    <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=NaufalRizqullah/opensource-clipping&type=rank&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=NaufalRizqullah/opensource-clipping&type=rank" />
    <img alt="Star History Rank" src="https://api.star-history.com/badge?repo=NaufalRizqullah/opensource-clipping&type=rank" />
    </picture>
    </a>
  </p>
</div>

---

## 🤝 Sponsors

Special thanks to our sponsors for supporting this project.

  <h3>🌟 Featured Sponsor: Mozhenzhen</h3>

  <a href="https://mozhenzhen.com/go/opensource-clipping">
    <img src="assets\sponsors\opensource-clippingxMozhenzhen.png" alt="OpenSource Clipping × Mozhenzhen">
  </a>

- 🐼 **Partner Pick: Stop overpaying for AI! Overpriced APIs? Fake models? Getting ripped off? Check [Mozhenzhen](https://mozhenzhen.com/go/opensource-clipping) before you buy:**
- 🏷️ **Tired of overpaying for tokens? [Price Check]** 2,000+ models · 350K+ listings. Compare official subscriptions, API relays, and pay-as-you-go rates side-by-side.
- 🛡️ **Worried about fake or nerfed models? [Verification]** 5,000+ API relays · 100K verification reports. Check real developer reviews and audit model authenticity.
- 🧭 **Looking for reliable accounts or top-ups? [Account & Top-Up Directory]** 1,200+ sellers · 20K+ products (accounts, top-ups, team seats) with upfront pricing, delivery speed, and warranty terms.
- 🎁 **Looking for free API credits? [Free Perks]** Daily updated free tiers, promos, and community relay hubs you can claim anytime.
- ⭐ **Always Free · Mozhenzhen doesn't sell AI services — rankings are purely data-driven** 👉 Check now: [mozhenzhen.com](https://mozhenzhen.com/go/opensource-clipping)

## Starwish

The experimental Starwish agent accepts an attached MP4 or a public video link from YouTube, Google Drive, TikTok or Instagram. Use Studio's `url` and optional `source` fields or the original `youtube_url`. Local Qwen3-4B GGUF via llama.cpp is the default. Operators can [enable Gemini, NVIDIA NIM, vLLM or LiteLLM](extension/agent/starwish/README.md#pilihan-provider-ai). Without manual ranges, the selected model chooses up to 30 non-overlapping highlights from the full transcript (one by default), subject to time and storage. Clips after the third arrive in `clips_extra.zip`. Each clip includes source audio and subtitles when available. Its metadata records rank, source timestamps, title and selection reason. For manual cuts or silent videos, specify one to three intervals.

[Quick start and example requests (Bahasa Indonesia)](extension/agent/starwish/USAGE.md) · [Starwish agent guide](extension/agent/starwish/README.md) · [Python contract and offline checks](extension/agent/starwish/ADAPTER.md)

---

## ✨ Features

| Feature | Description |
|---|---|
| **[Gaming Mode](#gaming-mode)** | Place the full webcam above a centered gameplay crop. Use a fixed split or match the panel height to the webcam. |
| **AI Transcriber** | Word-level transcription using **Faster-Whisper** (multilingual medium) |
| **AI Content Curator** | Analyzes video transcripts, selects highlights, and generates metadata using Google Gemini, NVIDIA NIM, self-hosted vLLM, or LiteLLM. |
| **Smart Auto-Framing** | Face-tracking via **[MediaPipe BlazeFace (Short-Range)](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector)** with Smooth Pan, Deadzone & anti-jitter algorithms |
| **Cinematic Teaser Hook** | 3-second hook with dark overlay, cinematic bars, and **TV Glitch** transition |
| **Karaoke Subtitles** | Word-by-word highlighted `.ASS` subtitles (Alex Hormozi / Veed style) |
| **Kinetic Typography** | AI-driven word emphasis with bounce/stagger animations & dual-font system |
| **B-Roll Integration** | Auto-fetches contextual stock footage from **Pexels** with crossfade & Ken Burns (Supports Hybrid, Split-Screen & Camera-Switch) |
| **Multi-Hook Intro (V2)** | Creates high-retention 3-4 micro-hook intros with flash/glitch transitions |
| **Smart Segment Trimming** | AI dynamically selects the best segments to cut out boring/silent parts |
| **Auto-BGM & Ducking** | Local BGM asset pool (`assets/bgm/`) with 2 modes: *sidechain ducking* (BGM auto-lowers during speech) or *background* (constant low volume). MP3 files auto-loop if shorter than the video |
| **Auto-Thumbnail** | Centered title sized to fit the font and frame. Uses the earlier of five seconds and the midpoint of the retained main footage. |
| **Watermark Engine** | Text & image watermarks with adjustable position (9 anchors), padding, opacity, and auto-scaling |
| **Cross-Platform Metadata** | YouTube title/description/tags + TikTok caption — all in English |
| **Auto YouTube Uploader** | Automatically upload highlight clips to YouTube with scheduling support and full metadata (optional) |
| **Auto Facebook Reels Uploader** | Upload Reels to Facebook Pages via Meta Graph API with smart scheduling — first clip publishes immediately, subsequent clips auto-schedule at configurable intervals (optional) |
| **Podcast Split-Screen** | Auto speaker diarization via **Pyannote** with top-bottom split-screen layout for podcasts (9:16). Supports **3+ speakers across multiple scenes** with per-speaker frozen frame fallback |
| **Podcast Camera Switch** | Auto active-speaker detection with scene-aware switching — full 9:16 crop focuses on whoever is talking; blurred pillarbox only when speakers in the same scene talk simultaneously (9:16) |
| **AI Voice-Over** | Adds a narrated introduction with **edge-tts**, a freeze frame, a waveform and ambient edge glow. The selected dialogue follows the introduction. |

## 📋 Prerequisites

**Experimental Kaggle vLLM setup:** the [Gemma 4 Q4 notebook](notebooks/kaggle-vllm-gemma4.ipynb) and [guide](docs/KAGGLE_VLLM.md) prepare an isolated server for a supported single 16 GB GPU. A supplied T4 log confirms one successful short-transcript evaluation after the attention workaround; full video/Studio validation remains pending. P100 is unsupported by this preset. Gemini remains the default provider.

- **Python** 3.10+
- **FFmpeg** installed and available in PATH
- **CUDA GPU** recommended (for Whisper; CPU fallback available)
- **AI provider**: a [Google Gemini API key](https://aistudio.google.com/apikey), NVIDIA NIM key, or a running self-hosted vLLM server ([configuration](docs/providers.md))
- **Pexels API Key** (optional, for B-roll — [get one here](https://www.pexels.com/api/))
- **HuggingFace Token** (optional, for split-screen / camera-switch — [get one here](https://huggingface.co/settings/tokens), requires accepting [Pyannote model agreement](https://huggingface.co/pyannote/speaker-diarization-3.1))

## ☁️ Running on Google Colab (Recommended)

If you don't have a local GPU, the easiest way to run this pipeline is via **Google Colab**.
Open a new Google Colab notebook, set the Runtime to **T4 GPU**, and create the following cells:

**Cell 1: Setup & Clone**
```python
!rm -rf ./* ./.*
!git clone https://github.com/your-username/opensource-clipping.git .
!pip install -r requirements.txt
```

**Cell 2: Setup API Keys**
```python
import os
from pathlib import Path
from google.colab import userdata

# Store your keys in Colab Secrets first!
GOOGLE_API_KEY = userdata.get("GOOGLE_API_KEY")

env_text = f"GOOGLE_API_KEY={GOOGLE_API_KEY}\n"
Path(".env").write_text(env_text, encoding="utf-8")
```

**Cell 3: Execute (Example including Kaggle fallback for float32)**
```python
URL_YOUTUBE = "https://www.youtube.com/watch?v=Dc4_aBFAYWE&pp=0gcJCdkKAYcqIYzv"
JUMLAH_CLIP = 10
RASIO = "9:16"
FONT_STYLE = "DEFAULT"
GEMINI_MODEL = "gemini-3-flash-preview"
# Use 'float32' for Kaggle CPU/T4 limitations, or 'float16' for standard Colab T4 GPUs
WHISPER_COMPUTE_TYPE = "float32"

!python main.py \
  --url "{URL_YOUTUBE}" \
  --clips {JUMLAH_CLIP} \
  --ratio "{RASIO}" \
  --font-style "{FONT_STYLE}" \
  --hook-duration 3 \
  --words-per-sub 5 \
  --gemini-model "{GEMINI_MODEL}" \
  --whisper-compute-type "{WHISPER_COMPUTE_TYPE}" \
  --no-bgm
```

> 💡 **New to this project?** Use the **[Quick Start Notebook](notebooks/Quick_Start.ipynb)** — a beginner-friendly notebook with minimal configuration, step-by-step English instructions, and only 3 settings to change (YouTube URL, total clips, and Whisper model).
>
> We also include `notebooks/Lib_OpenSource_Clipping.ipynb` as a full-featured template.

Both notebooks include an optional **YouTube Cookies Setup** cell. After project setup, upload a Netscape-format `cookies.txt` export and set `YOUTUBE_COOKIES_FILE` to its path, such as `/content/cookies.txt` in Colab or a file in a private Kaggle Input. The default reads `OSC_YOUTUBE_COOKIES_FILE` from the environment; an empty value retains automatic detection of `youtube_cookies.txt`. Explicit paths take priority and must point to an existing file. Re-run the cookie cell after changing the path. Keep cookie files private.

Both also offer **Gemini or vLLM**. Before installing dependencies, set `AI_PROVIDER = "vllm"` and configure an existing endpoint/model, or enable `START_LOCAL_VLLM = True` to prepare separate Python 3.12 application/server environments and run the existing GPU preflight, startup, and short evaluation. Gemini remains the default; vLLM does not require `GOOGLE_API_KEY`. Local hosting uses Whisper CPU/int8 and includes an explicit Stop cell. See [notebook provider setup](docs/providers.md#quick-start-and-lib-notebooks).

---

## 🎬 Web Studio (GitHub Pages + Remote GPU)

The **Clipping Studio** is a browser-based dashboard hosted for free on **GitHub Pages** that connects to a Kaggle/Colab notebook as its backend — giving you a full GUI to control the AI clipping pipeline without any local setup.

**🔗 Open Studio:** [naufalrizqullah.github.io/opensource-clipping/studio/](https://naufalrizqullah.github.io/opensource-clipping/studio/)

**Interface language:** Studio opens in **English (EN)** by default. Select **ID · Bahasa Indonesia** from **Language** in the sidebar (open the menu on mobile) to switch instantly. Your choice is remembered across Studio pages and browser reloads, without clearing form inputs. This changes the interface language; generated video content and backend logs keep their original language. See the [Studio translation guide](docs/STUDIO_I18N.md) for contributor details.

**🎥 Video Guide:**

[![Watch the usage guide on YouTube](https://img.youtube.com/vi/L_N8zEJhm6M/maxresdefault.jpg)](https://www.youtube.com/watch?v=L_N8zEJhm6M)

### How It Works

```
┌─────────────────────┐     HTTPS (ngrok)     ┌──────────────────────────┐
│   GitHub Pages      │ ◄──────────────────►   │   Kaggle / Colab         │
│   (Static Frontend) │                        │   (FastAPI + GPU)        │
│                     │   POST /api/jobs       │                          │
│   studio/index.html │ ────────────────────►  │   web/api/app.py         │
│   studio/new-job    │   GET  /api/jobs/:id   │   clipping pipeline      │
│   studio/settings   │ ◄────────────────────  │   Whisper + Gemini       │
└─────────────────────┘                        └──────────────────────────┘
        FREE                                           FREE (GPU)
```

### Quick Start

1. **Start the backend** — Open the latest [`notebooks/kaggle-studio-server.ipynb`](notebooks/kaggle-studio-server.ipynb) in Kaggle (or Colab), enable Internet and a GPU, add your API keys to Secrets, and run the cells in order. **Prepare Python 3.12** supports a Python 3.13 notebook kernel by preparing a separate interpreter; the kernel stays unchanged. The notebook uses temporary storage for installed environments. Select the CPU Torch profile to further reduce Studio's disk usage. Keep `START_LOCAL_VLLM=False` for Gemini/NVIDIA, or enable it to prepare Gemma 4 Q4 in a separate server environment and run its short evaluation. The **Public URL** appears only after the backend passes readiness checks. See the [setup and troubleshooting guide](docs/KAGGLE_STUDIO.md).

2. **Open the Studio** — Visit [the Studio page](https://naufalrizqullah.github.io/opensource-clipping/studio/) in your browser.

3. **Connect** — Click the **Connect** button in the sidebar, paste the tunnel URL, and click **Test & Connect**.

4. **Create a job** — Go to **New Job**, enter a YouTube URL, configure your clip settings, and hit **Start Clipping**. Monitor progress in real-time from the Dashboard.

> **Note:** The tunnel URL changes each time the notebook restarts. The Studio saves your last URL in `localStorage` for convenience, but you'll need to update it after each new session.

---

## Managed Studio and HTTP API

Open [Managed Studio](docs/managed-studio.md) at `/studio/` on the managed
server. Sign in with your operator-issued access key to upload a video or
submit an approved URL, choose clip settings, track jobs and download private
results. The browser interface is in Indonesian and serves all assets locally.

For applications that need private jobs, run the [managed API](docs/managed-api.md)
as a separate process. It accepts MP4 uploads and operator-approved direct URLs,
returns a job ID before processing, and serves results to their owner. One worker
uses the shared Python engine and a durable SQLite queue on a single host.
Existing Studio clients keep using `/api/jobs`.

The optional [credit sandbox](docs/managed-billing.md) reserves source minutes,
records usage and estimates per-job costs from operator-supplied test rates.
It is disabled by default. No real payments are processed.

The [single-host operations guide](docs/managed-operations.md) covers local job
traces, verified backups, restores to a new directory and version rollback.
Startup preserves pending jobs if their core version differs from the installed one.

## Python API

To use the engine in another application, build a wheel from this checkout with
`uv build --wheel`. Install the local wheel with the `runtime` extra in that
application's environment. The [packaging guide](docs/packaging.md) covers the
installation commands, FFmpeg, optional assets, and offline tests. Web Studio
and the extensions are distributed separately from the core wheel.

Call the runner once per source. The example uses Gemini and reads
`GOOGLE_API_KEY` from the process
environment. Importing the public types only needs the Python standard library.

```python
from uuid import uuid4
from clipping import ClipRequest, ClippingEngine, ExecutionContext

request = ClipRequest(source="https://www.youtube.com/watch?v=EXAMPLE1234", max_clips=3)
context = ExecutionContext(job_id=uuid4().hex, work_dir="work")
result = ClippingEngine().run(
    request, context=context, on_progress=lambda event: print(event.stage, event.percent)
)
for clip in result.clips:
    print(clip.rank, clip.title, clip.artifacts["video"])
```

For a trusted local MP4, set `source_platform="local"` and pass its path as
`source`. Use a fresh job ID per run. The manifest and clips live under
`work/<job_id>/outputs/`. Pass `is_cancelled=stop_event.is_set` to stop between
stages and keep finished clips. Check `result.status` for `completed`, `partial`
or `cancelled`. Catch `clipping.ClipError` for failures, including
`NO_HIGHLIGHTS` and `RENDER_FAILED`.

The API supports one active job per process. The CLI and Studio jobs now use
this same engine through thin channel adapters; channel-only options and
credentials stay in `ExecutionContext` and are never serialized into
`ClipRequest`. See the
[Python API contract](docs/plans/opensource-clipping-development-plan.md#4-kontrak-publik-python-v1)
for settings, cache behavior, validation, and offline tests.

## 🚀 Local Quick Start

Base dependencies remain in `requirements.txt` at the repository root. Specialized profiles and constraints are grouped in [requirements/](requirements/README.md).

```bash
# 1. Clone the repo
git clone https://github.com/your-username/opensource-clipping.git
cd opensource-clipping

# 2. Install dependencies (pick one)
pip install -r requirements.txt          # pip / Colab
# uv sync --extra runtime               # CLI and Python processing dependencies

# 3. Set up API keys
cp .env.sample .env
# Edit .env and add your GOOGLE_API_KEY

# 4. Run (Must include --url)
python main.py --url "https://youtube.com/watch?v=VIDEO_ID"
# 5. Examples of Execution

# Standard run (Default options with 5 clips)
python main.py --url "https://youtube.com/watch?v=VIDEO_ID" --clips 5 --ratio 16:9

# Using YouTube Cookies (To avoid 403 Forbidden / bot detection errors)
python main.py --url "https://youtube.com/watch?v=VIDEO_ID" --yt-cookies chrome
# or using an exported cookies.txt file
python main.py --url "https://youtube.com/watch?v=VIDEO_ID" --yt-cookies youtube_cookies.txt

# Batch Processing (Multi-URL) & Cleanup Source
# Process multiple videos sequentially and auto-delete original videos after rendering
python main.py --url "https://youtube.com/watch?v=ID1" "https://youtube.com/watch?v=ID2" --clips 3 --ratio 9:16 --cleanup-source

# Prefer highest available source quality (default behavior)
python main.py --url "https://youtube.com/watch?v=VIDEO_ID" --source-height max

# Cap source download to 1440p (2K)
python main.py --url "https://youtube.com/watch?v=VIDEO_ID" --source-height 1440

# Sharper output tuning (works for normal and dynamic-split modes)
python main.py --url "https://youtube.com/watch?v=VIDEO_ID" \
  --source-height 2160 \
  --video-cq 19 \
  --video-crf 17 \
  --video-preset slow \
  --video-scale-algo lanczos

# Advanced run (Using YOLOv8 GPU Face Tracking & Custom Fonts)
python main.py --url "https://youtube.com/watch?v=VIDEO_ID" \
  --clips 7 \
  --face-detector yolo \
  --yolo-size 8m \
  --font-style STORYTELLER

# Podcast Split-Screen (2 speakers, 9:16)
python main.py --url "https://youtube.com/watch?v=PODCAST_ID" \
  --clips 3 \
  --ratio "9:16" \
  --split-screen

# Podcast Camera Switch (auto-switches to active speaker, blurred pillarbox on overlap)
python main.py --url "https://youtube.com/watch?v=PODCAST_ID" \
  --clips 3 \
  --ratio "9:16" \
  --camera-switch \
  --switch-hold-duration 2.0 \
  --switch-blend-duration 0.0

# Multi-Speaker Podcast (3 speakers across 2 scenes)
python main.py --url "https://youtube.com/watch?v=PODCAST_ID" \
  --clips 3 \
  --ratio "9:16" \
  --camera-switch \
  --diarization-speakers 3

# Manual Custom Hook (using external .mp4 clip)
python main.py --url "VIDEO_URL" --hook-source "DRIVE_URL_OR_PATH" --hook-source-start 5.0 --hook-duration 4

# Ultra-HD 2K Rendering (Fetch 1440p and render at native 1440p vertical resolution with sharpening)
python main.py --url "VIDEO_URL" --source-height 1440 --render-height source --video-sharpen

# Use NVIDIA NIM (DeepSeek-V3) instead of Gemini
python main.py --url "VIDEO_URL" --ai-provider nvidia --nvidia-model "deepseek-ai/deepseek-v4-pro"

# Self-hosted vLLM (start the server first; single-GPU Kaggle uses CPU Whisper)
python main.py --url "VIDEO_URL" --ai-provider vllm --clips 1 --whisper-device cpu --whisper-compute-type int8

# Square output for Instagram Feed (1:1)
python main.py --url "VIDEO_URL" --ratio "1:1" --clips 5

# Instagram/Facebook portrait (4:5)
python main.py --url "VIDEO_URL" --ratio "4:5" --clips 5

# Classic portrait (3:4)
python main.py --url "VIDEO_URL" --ratio "3:4" --clips 5

# TikTok source
python main.py --url "https://www.tiktok.com/@username/video/1234567890" --source tiktok --clips 3

# Instagram source
python main.py --url "https://www.instagram.com/reel/123456789/" --source instagram --clips 3

# Google Drive source
python main.py --url "https://drive.google.com/file/d/1234567890/view" --source gdrive --clips 3
```

### Using LiteLLM (Optional AI Provider)

LiteLLM provides access to additional AI models from OpenAI,
Anthropic, Google Vertex AI, OpenRouter, and self-hosted
inference servers such as Ollama.

Install the optional dependency from the project root:

```bash
pip install -r requirements/litellm.txt
```

**Example 1: OpenAI**

Add the following configuration to your `.env` file:

```env
AI_PROVIDER=litellm
LITELLM_MODEL=openai/gpt-4o
OPENAI_API_KEY=your_openai_api_key
```

Run the clipping pipeline:

```bash
python main.py --url "VIDEO_URL" --ai-provider litellm --litellm-model "openai/gpt-4o" --clips 5
```

**Example 2: Local model with Ollama (Experimental)**

Install Ollama and download the model:

```bash
ollama pull qwen2.5:7b
```

Ensure the Ollama server is running, then configure `.env`:

```env
AI_PROVIDER=litellm
LITELLM_MODEL=ollama_chat/qwen2.5:7b
OLLAMA_API_BASE=http://localhost:11434
```

Run the clipping pipeline:

```bash
python main.py --url "VIDEO_URL" --ai-provider litellm --litellm-model "ollama_chat/qwen2.5:7b" --clips 5
```

Local models do not require a paid cloud API, but sufficient
RAM, GPU memory, and context length are required.

> LiteLLM is optional. Gemini remains the default AI provider.
> Keep API keys private and never commit your `.env` file.

See [AI Provider Configuration](docs/providers.md) and
[LiteLLM Documentation](https://docs.litellm.ai/)
for more information.

## ⚙️ CLI Options

```
python main.py --help
```

| Argument | Default | Description |
|---|---|---|
| `--url`, `-u` | — | Video URL to process (Required) |
| `--yt-cookies` | `None` | Cookies from browser (e.g. `chrome`) or path to `cookies.txt` to avoid yt-dlp blocks |
| `--source` | `youtube` | Video source platform. Choices: `youtube`, `tiktok`, `instagram`, `gdrive`. |
| `--clips`, `-n` | `7` | Number of highlight clips to generate |
| `--ratio`, `-r` | `9:16` | Output aspect ratio (`9:16`, `16:9`, `1:1`, `3:4`, `4:5`) |
| `--source-height` | `max` | Preferred source download max height (`max`, `1080`, `1440`, `2160`, etc.) |
| `--ai-provider` | `gemini` | AI provider for analysis (`gemini`, `nvidia`, `vllm`, or `litellm`). See [provider settings](docs/providers.md). |
| `--litellm-model` | `LITELLM_MODEL` | LiteLLM model name with provider prefix (e.g. `openai/gpt-4o`). |
| `--nvidia-model` | `deepseek...` | Model name for NVIDIA NIM API (e.g. `deepseek-ai/deepseek-v3`). |
| `--render-height` | `1080` | Short edge of the output in pixels (`1080`, `1440`, `2160`, or `source` to use the source height) |
| `--video-bitrate` | `auto` | Target video bitrate (e.g. 8M, 12M, auto). 'auto' scales based on resolution. |
| `--video-sharpen` | — | Apply a subtle sharpening filter for clearer output. |
| `--video-cq` | `23` | NVENC CQ quality target (lower is sharper). [Range: 15-20 (Ultra Sharp), 21-25 (Standard), 26-50 (Blurry)] |
| `--video-crf` | `20` | libx264 CRF quality target (lower is sharper). [Range: 15-20 (Ultra Sharp), 21-25 (Standard), 26-50 (Blurry)] |
| `--video-preset` | `auto` | Encoder preset override (NVENC: `p1`-`p7`, x264: `ultrafast`-`veryslow`). Use `auto` for default. |
| `--video-scale-algo` | `lanczos` | Resize algorithm for render (`lanczos`: sharp, `bicubic`: balanced, `area`/`bilinear`: fast/blurry) |
| `--words-per-sub` | `5` | Max words per karaoke subtitle group |
| `--hook-duration` | `3` | Hook teaser duration (seconds) |
| `--font-style` | `HORMOZI` | Font preset (`DEFAULT`, `STORYTELLER`, `HORMOZI`, `CINEMATIC`) |
| `--no-broll` | — | Disable B-roll footage |
| `--no-hook` | — | Disable hook glitch teaser |
| `--hook-source` | `None` | Google Drive URL or local path for a single custom hook video (.mp4) |
| `--hook-source-start` | `0.0` | Start time in seconds for the custom hook video |
| `--no-bgm` | — | Disable background music |
| `--bgm-mode` | `ducking` | BGM mixing mode: `ducking` (sidechain compress — BGM auto-lowers during speech) or `background` (constant low volume mix) |
| `--edge-glow` | `False` | Apply ambient edge glow to the entire output video (hook, clip, broll, voiceover). By default, glow only appears on voice-over intros. |
| `--edge-glow-mode` | `smooth` | Edge glow rendering strategy: `default` (original 10s loop, may stutter at loop points), `smooth` (10s loop with auto-adjusted speed for seamless loop), `full` (renders full duration, heavier but zero stutter). |
| `--watermark` | `False` | Enable watermark overlay on rendered clips |
| `--text` | `None` | Watermark text to overlay (e.g. 'Channel Name') |
| `--image` | `None` | Path to watermark image (PNG with alpha recommended, also supports JPG, JPEG, WEBP) |
| `--opacity` | `70` | Watermark opacity in percent (1-100) |
| `--position` | `center-right`| Watermark position (9 anchors: `top-left`, `center-right`, etc.) |
| `--padding` | `0` | Watermark padding from the nearest edge in pixels |
| `--watermark-font-size` | `0` | Watermark font size in pixels (0 = auto ~3% frame height) |
| `--watermark-scale` | `15` | Watermark image height as % of frame height (1-100) |
| `--no-subs` | — | Disable all subtitle rendering |
| `--no-karaoke` | — | Use clean text instead of karaoke highlight |
| `--advanced-text` | `False` | Enable kinetic typography (word scaling & animation) |
| `--advanced-text-hook` | `False` | Enable kinetic typography specifically on the hook teaser |
| `--use-dlp-subs` | — | Use YouTube's built-in subtitles to speed up process (skips Whisper if found) |
| `--face-detector` | `mediapipe` | AI model for face tracking (`mediapipe` or `yolo`) |
| `--box-face-detection` | `False` | Draw yellow bounding boxes for tracking debug |
| `--dev-mode` | `False` | **[Experimental]** Enable 16:9 context visualization for 9:16 tracking/stabilization process |
| `--dev-mode-with-output` | `False` | **[Experimental]** Generates both the final production video and the dev dashboard video simultaneously. |
| `--dev-mode-with-output-merge` | `False` | **[Experimental]** Generates a merged ultrawide side-by-side video of the final output and the dev dashboard with boxed framing (v0.9.3). |
| `--track-lines` | `False` | Draw crosshair tracking lines extending from the face box to the boundaries |
| `--static-crop` | `False` | Disable face tracking and use static center crop for `1:1`, `3:4`, and `4:5` formats |
| `--yolo-size` | `8m` | YOLO face track model (`8n`, `8s`, `8m`, `8n_v2`, `9c`) |
| `--whisper-model` | `medium` | Whisper model size ([see here](https://github.com/SYSTRAN/faster-whisper?tab=readme-ov-file#whisper) for options) |
| `--whisper-device` | `auto` | Whisper device (`cuda`, `cpu`, `auto`) |
| `--whisper-compute-type` | `float16` | Whisper uses FP16 on CUDA and falls back to INT8 on CPU. You can also select `float32` or `int8`. |
| `--gemini-model` | `gemini-3-flash-preview` | Gemini model name |
| `--gemini-fallback-model` | `gemini-2.5-flash` | Gemini fallback model name if main model fails |
| `--load-gemini-json` | `False` | Load the saved `gemini_response.json` from the output directory to bypass the Gemini API call |
| `--layout` | `standard` | Use `gaming-split` for [Gaming Mode](#gaming-mode) in a 9:16 video |
| `--facecam-roi` | `auto` | Detect a stable webcam near either side or provide `x:y:width:height` in source pixels |
| `--top-ratio` | `0.35` | Facecam share of the output height, between 0 and 1 exclusive. Gameplay gets the rest. |
| `--auto-facecam-height` | Off | Match the panel height to the webcam aspect ratio on each clip. Keeps the manual percentage. |
| `--game-crop` | `1:1` | Center crop the gameplay to `1:1` or `3:4` before fitting the lower panel |
| `--split-screen` | `False` | Enable split-screen mode for podcasts (9:16 only, requires `HF_TOKEN`). Supports 3+ speakers across multiple scenes |
| `--dynamic-split` | `False` | Automatically switch between full-screen and split-screen based on activity (requires `--split-screen`) |
| `--split-trigger` | `diarization` | Trigger for splitting: `diarization` (audio-based) or `face` (visual count) |
| `--diarization-speakers` | `auto` | Number of speakers for diarization (set to `3` for exact 3 speakers, or `auto` for visual AI auto-detection) |
| `--camera-switch` | `False` | Enable camera-switch mode for podcasts — full 9:16 crop switches to the active speaker; blurred pillarbox on simultaneous speech (9:16 only, requires `HF_TOKEN`) |
| `--switch-hold-duration` | `2.0` | Min seconds to hold on current speaker before switching (camera-switch only) |
| `--switch-blend-duration` | `0.0` | Transition duration when switching speakers (0 = instant snap, 0.2 = smooth blend) |
| `--split-zoom` | `1.0` | Manual zoom factor for split-screen panels (e.g. 1.2, 1.5) |
| `--split-v-align` | `0.5` | Vertical alignment for split-screen panels (0.0=top, 0.5=center, 1.0=bottom) |
| `--split-auto-zoom` | `False` | **[New]** Automatically zoom into each panel to separate speakers for a clean frameless look |
| `--split-max-zoom` | `2.5` | Maximum zoom limit allowed for auto-zoom (default: 2.5) |
| `--track-step` | `None` | Face detection frequency in seconds (default: `0.25`) |
| `--track-deadzone` | `None` | Camera deadzone ratio where subject stays centered (default: `0.15`) |
| `--track-smooth` | `None` | Camera catch-up speed factor (default: `0.30`) |
| `--track-jitter` | `None` | Pixel threshold to ignore micro-shakes (default: `5`) |
| `--track-snap` | `None` | Jump threshold to trigger hard cut between speakers (default: `0.25`) |
| `--track-conf` | `0.55` | **[Experimental]** Face detection confidence threshold (raise to prevent ghosts) |
| `--track-smooth-window` | `12` | **[Experimental]** Frame window for layout stability (12 frames ≈ 0.5s) |
| `--scene-cut-threshold` | `18` | **[Experimental]** Sensitivity for camera-cut detection (instantly resets history) |
| `--track-iou-threshold` | `0.2` | **[Experimental]** Overlap threshold for merging duplicate detections |

## 📐 Aspect Ratios

OpenSource Clipping supports **5 output aspect ratios**. All vertical/square ratios include **face-tracking** by default to keep the subject centered.

| Ratio | Output | Face Tracking | Best For |
|---|---|---|---|
| `9:16` | 1080×1920 | ✅ Yes | TikTok, Reels, YouTube Shorts |
| `16:9` | 1920×1080 | ❌ No (letterbox if source differs) | YouTube, Landscape content |
| `1:1` | 1080×1080 | ✅ Yes (can disable via `--static-crop`) | Instagram Feed, Twitter/X |
| `3:4` | 1080×1440 | ✅ Yes (can disable via `--static-crop`) | Instagram Portrait, Pinterest |
| `4:5` | 1080×1350 | ✅ Yes (can disable via `--static-crop`) | Instagram/Facebook Feed |

> [!NOTE]
> When using `16:9` output with a non-16:9 source (e.g., vertical video), the system applies **letterboxing** (black bars) to preserve the original proportions instead of stretching.

## Gaming Mode

**Gaming Split** turns a recording with an embedded webcam into a 9:16 clip. The webcam goes on top and a centered crop of the gameplay fills the rest. You can choose the webcam area, panel height and gameplay crop independently.

### Automatic webcam and height

In Web Studio, choose **Aspect Ratio → 9:16 · Gaming Split**. In Managed Studio, choose **9:16 → Tata letak → Gaming Split**. Leave the facecam area blank and select **Facecam height → Auto · Match webcam aspect ratio**. Keep **Game crop** at **1:1** for a wider view.

To render one clip with the original audio and no extra overlays, replace `VIDEO_URL` with your video link and run this from the project root.

```bash
python main.py --url "VIDEO_URL" --clips 1 --source-height 1080 --render-height 1080 --ratio 9:16 --layout gaming-split --facecam-roi auto --auto-facecam-height --game-crop 1:1 --no-broll --no-hook --no-bgm --no-subs
```

`--source-height 1080` requests up to 1080p. The available source quality can be lower. For 9:16, `--render-height 1080` produces **1080×1920**.

### Panel settings

| Setting | Default in Gaming Split | How to change it |
|---|---|---|
| Webcam area | Automatic detection | Use `--facecam-roi auto` or specify `x:y:width:height` in source pixels. |
| Panel height | Manual, 35% webcam and 65% gameplay | Use `--auto-facecam-height` to fit the entire webcam without blurred margins. Switch back to **Manual** in Studio to restore your percentage. |
| Manual percentage | `--top-ratio 0.35` | Enter `50` in Studio or pass `--top-ratio 0.5` for a 50/50 split. Omit `--auto-facecam-height` to use this value. |
| Gameplay crop | `--game-crop 1:1` | Choose `3:4` for a narrower view. The renderer trims the centered crop to fill the panel. Increasing the gameplay height can hide more of the sides. |

For example, a **440×376** webcam scaled to 1080 pixels wide needs **922 pixels** of height after rounding to the nearest even pixel. Gameplay gets the remaining **998 pixels**. With a fixed 35% split, the panels are 672 and 1248 pixels high. In that case, a detected webcam may have blurred margins, while a manually selected area is cropped to fill the panel.

### Manual framing and troubleshooting

Open the [local crop preview](docs/studio/gaming-crop.html) with a video at the same resolution as the render source. Drag a rectangle around the webcam and copy the coordinates. This example selects a 400×240 webcam starting at (24, 480) and gives it 40% of the screen.

```bash
python main.py --url "VIDEO_URL" --source-height 1080 --ratio 9:16 --layout gaming-split --facecam-roi 24:480:400:240 --top-ratio 0.40 --game-crop 3:4 --no-broll
```

- MediaPipe looks for a stable face near either side. For YOLO, install the `yolo` extra and pass `--face-detector yolo`. The renderer keeps one crop through each highlight, including trims and hooks from the same source.
- If detection fails or two faces compete, the clip falls back to a centered 9:16 crop. Use manual coordinates for a centered webcam, a group or a transparent overlay. You can still enable automatic height. If the selection leaves no room for gameplay, the manual percentage applies.
- Keep podcast split, camera switching and director preview modes off. B-roll, when enabled, covers only the gameplay panel.

For Python, pass `layout="gaming-split"`, `facecam_roi="auto"`, `auto_facecam_height=True` and `game_crop="1:1"` to `ClipRequest`. Set `auto_facecam_height=False` to use `top_ratio`.

## 🎙️ Podcast Modes

When processing podcast videos, you can choose between several intelligent rendering modes. These modes support **3+ speakers across multiple scenes**.

### 1. **`--split-screen` (Split Layout)**
Divides the screen into panels to show multiple speakers simultaneously.
*   **Default:** Permanent **Top-Bottom** layout (supports 3+ speakers via panel-swapping).
*   **`--dynamic-split`:** Automatically switches between **Full 9:16** (when 1 person is talking/visible) and **Split** (when 2+ are active).
*   **Trigger Modes (`--split-trigger`):**
    *   **`diarization` (Default):** Uses audio to know who is talking. Requires `HF_TOKEN`. Dimming effect on inactive speaker.
    *   **`face`:** Uses visual face count. **No token required**. No dimming effect.
*   **Optimization Features:**
    *   **Smart Separation Zoom (`--split-auto-zoom`):** Dynamically adjusts the zoom level of each panel to keep the framing tight on the speaker while excluding other detected faces. Ensures no "overlap" even when subjects are sitting close together.
    *   **Vertical Tracking:** Automatically follows face height, keeping the subject centered vertically (adjustable via `--split-v-align`).
*   **Best for:** Educational podcasts or when reaction shots are important.

### 2. **`--camera-switch` (Cinematic Switching)**
Mimics professional editing by focusing only on the active speaker in full screen.
*   **View:** **Full 9:16** that cuts between speakers.
*   **Scene-Aware:** Automatically uses **Blurred Pillarbox** if two people in the same wide-shot are talking; otherwise stays in clean full-crop.
*   **Best for:** Storytelling, interviews, or high-energy clips.

---

### **Comparison Table**

| Feature | `--split-screen` | `--camera-switch` |
| :--- | :--- | :--- |
| **Visual Layout** | Split (Top-Bottom) | Full Screen (Switching) |
| **Dynamic Mode** | ✅ `--dynamic-split` (Auto-toggle) | ✅ Always Dynamic |
| **Trigger Source** | Audio or Visual (`--split-trigger`) | Audio Only (Diarization) |
| **Reaction Shots** | ✅ Both speakers visible | ❌ Only 1 speaker visible |
| **Requirement** | Optional `HF_TOKEN` (Visual mode needs no token) | `HF_TOKEN` (Required) |

> [!TIP]
> Use `--split-screen --dynamic-split --split-trigger face` for the fastest rendering without needing any special API tokens or Diarization models.

---

## 🚀 Quick Start Examples

```bash
# 1. Standard AI Clipping (7 clips, 9:16)
python main.py --url "VIDEO_URL"

# 2. Dynamic Split-Screen (Visual-based, NO TOKEN REQUIRED)
python main.py --url "VIDEO_URL" --split-screen --dynamic-split --split-trigger face

# 3. Dynamic Split-Screen (Audio-based, Highlight active speaker, needs HF_TOKEN)
python main.py --url "VIDEO_URL" --split-screen --dynamic-split --split-trigger diarization

# 4. Cinematic Camera Switch (Needs HF_TOKEN)
python main.py --url "VIDEO_URL" --camera-switch

# 5. Smart Separation Split-Screen (Auto-Zoom & Vertical Track)
python main.py --url "VIDEO_URL" --split-screen --dynamic-split --split-trigger face --split-auto-zoom --split-v-align 0.4

# 6. Square output (1:1) with Split-Screen
python main.py --url "VIDEO_URL" --ratio "1:1" --split-screen --dynamic-split --split-trigger face

# 7. Hook V2 + Segment Trimming (default)
python main.py --url "VIDEO_URL" --hook-v2

# 8. Hook V2 + Aggressive Silence Trimming
python main.py --url "VIDEO_URL" --hook-v2 --silence-trim

# 9. Hook V2 without Segment Trimming (full render)
python main.py --url "VIDEO_URL" --hook-v2 --no-segment-trim

# 10. Hook V2 Custom: 4 micro-hooks with glitch style
python main.py --url "VIDEO_URL" --hook-v2 --hook-v2-items 4 --hook-v2-style "glitch_fast"
```

> [!IMPORTANT]
> Audio-based features (diarization) require a **HuggingFace Token** (`HF_TOKEN`) in your `.env` file and acceptance of the Pyannote model agreement on HuggingFace.

## 🗣️ AI Voice-Over Commentary

Enable `--voiceover` to play a narrated introduction after the optional hook. Studio uses the retained transcript to write a script, then sends it to **edge-tts** for speech synthesis. When word timestamps are available, words outside the retained intervals are excluded. Studio skips automatic commentary if no dialogue remains.

The introduction freezes the first retained image and shows a waveform, ambient edge glow and narration captions when enabled. Studio reserves half a second after speech and rounds up to a whole video frame. The main clip then plays with its own dialogue and subtitles. [Starwish narration](extension/agent/starwish/README.md#narasi-pembuka-dengan-ai) uses the same timing rules with local Supertonic 3 speech and its own pause settings.

**Examples**
```bash
# Basic voice-over (Uses default en-US-AvaNeural and English language)
python main.py --url "VIDEO_URL" --voiceover

# Voice-over in Indonesian with reaction style
python main.py --url "VIDEO_URL" --voiceover --voiceover-lang id --voiceover-voice id-ID-ArdiNeural --voiceover-style reaction
```

**Config Options:**
- `--voiceover-voice`: Choose the TTS voice (e.g. `en-US-AvaNeural`, `id-ID-GadisNeural`).
- `--voiceover-lang`: Script language (`en` or `id`).
- `--voiceover-style`: `analysis` (default), `reaction`, `lesson`, or `summary`.
- `--voiceover-length`: Length of the script (`short` [default: 5-15s], `normal` [20-40s], `long` [40-60s]).
- `--voiceover-volume`: Volume of narrator (default 1.0).
- Studio accepts `--original-volume` for compatibility. It has no effect on the separate introduction.
- `--edge-glow`: Apply the ambient edge glow effect to the **entire** video, instead of just the voice-over intro.
- `--edge-glow-mode`: Edge glow strategy (`default`, `smooth` [default], or `full`). `smooth` mathematically adjusts speed to remove stuttering in loops.

## 🎵 BGM (Background Music) Settings

- `--no-bgm` : Disable the BGM feature entirely.
- `--bgm-mode ducking` *(default)* : **Sidechain Ducking** mode — BGM volume automatically lowers when the speaker is talking, then rises during pauses. Provides a professional effect like premium podcasts/YouTube videos.
- `--bgm-mode background` : **Constant Background** mode — BGM plays at a stable, low volume throughout the video without dynamic adjustments. Best for content with few pauses.

> 📁 **BGM Setup:**
> Place your royalty-free `.mp3` files into the `assets/bgm/<mood>/` folder (e.g., `assets/bgm/chill/`, `assets/bgm/epic/`, `assets/bgm/sad/`, `assets/bgm/upbeat/`, `assets/bgm/suspense/`). The script will **randomly** select a song from the mood folder requested by the AI. If the folder is empty, BGM will be skipped automatically.
>
> BGM files shorter than the video will be **auto-looped** (`-stream_loop -1`).
>
> See `assets/bgm/README.md` for recommended sources to download free BGM.

## 🎬 Understanding Hook V2 & Segment Trimming

### Final Video Structure

```
[Hook V2 Intro] → [MAIN CLIP] → done
   ↑                    ↑
   Rapid micro-hooks    This part is affected by Segment Trimming
   (0.5-2s × 3-4)
```

**Hook V2** and **Segment Trimming** are two independent features that operate on different parts of the video.

### Hook V2 (Multi-Hook Intro)

Hook V2 creates a **rapid-fire intro** at the beginning of the video — 3-4 short clips (0.5-2 seconds) taken from the most punchy/controversial moments within the clip. Each piece is separated by a white flash or glitch transition. The goal: **stop the viewer from scrolling** within the first 3-5 seconds.

```
Example Hook V2:
  [Clip 1: "NOBODY DARES" (1s)] → ⚡flash → [Clip 2: "THEY'RE ALL WRONG" (0.8s)] → ⚡flash → [Clip 3: "HERE'S THE TRUTH" (1.2s)] → [MAIN CLIP]
```

### Segment Trimming

Segment Trimming only applies to the **main clip** (after the hook). AI analyzes the main clip and **removes** boring sections — they're not sped up, they're **cut out entirely**, and the good parts are stitched together seamlessly.

```
Example:
  Main clip: second 30 - 90 (60 seconds total)
  
  AI finds:
    ✅ Second 30-55 : strong content, engaging
    ❌ Second 55-58 : speaker pauses/filler (removed)
    ✅ Second 58-90 : strong punchline

  Result: segment 1 + segment 2 joined directly
  Final duration: 57 seconds (3 seconds of filler removed)
```

### Flag Comparison

| Flag | Behavior | Affected Part |
|---|---|---|
| *(default, no flag)* | AI smart-trims boring/filler sections | Main clip only |
| `--silence-trim` | AI trims more aggressively — pauses >0.5s removed | Main clip only |
| `--no-segment-trim` | No trimming, full start-to-end render | Main clip only |

> [!NOTE]
> - **Hook V2 is not affected** by any of the above flags. Hook V2 always picks its rapid-fire clips as chosen by AI.
> - **`--no-hook` only disables Hook V1** (the 3-second glitch teaser). Hook V2 (`--hook-v2`) works independently even when `--no-hook` is active.
> - Segment Trimming and Silence Trimming **work without Hook V2** — just omit the `--hook-v2` flag.
> - If AI determines the entire clip is already tight and engaging, `keep_segments` will contain a single segment spanning the full duration (same effect as `--no-segment-trim`).

---

## 🐍 Recommended Configurations (Notebook/Colab)

These are verified configurations for optimal results in different scenarios.

### 1. Standard Mode (Standard Clipping)
Best for general videos where you want the best accuracy and focus.
```python
# Constants for Standard Clipping
URL_YOUTUBE = "https://www.youtube.com/watch?v=UXhdIF8kvCI"
JUMLAH_CLIP = 7
RASIO = "9:16"
FONT_STYLE = "DEFAULT"
GEMINI_MODEL = "gemini-2.0-flash"

!python main.py \
  --url "{URL_YOUTUBE}" \
  --clips {JUMLAH_CLIP} \
  --ratio "{RASIO}" \
  --font-style "{FONT_STYLE}" \
  --hook-duration 3 \
  --words-per-sub 5 \
  --face-detector yolo \
  --gemini-model "{GEMINI_MODEL}" \
  --no-bgm \
  --no-subs \
  --no-broll \
  --use-dlp-subs
```

### 2. Split-Screen Mode (Podcasts)
Optimized for podcasts with 2+ speakers using stable YOLO detection.
```python
# Constants for Split-Screen
URL_YOUTUBE = "https://www.youtube.com/watch?v=UXhdIF8kvCI"
JUMLAH_CLIP = 3
RASIO = "9:16"
FONT_STYLE = "DEFAULT"
GEMINI_MODEL = "gemini-2.0-flash"

!python main.py \
  --url "{URL_YOUTUBE}" \
  --clips {JUMLAH_CLIP} \
  --ratio "{RASIO}" \
  --font-style "{FONT_STYLE}" \
  --hook-duration 3 \
  --words-per-sub 5 \
  --gemini-model "{GEMINI_MODEL}" \
  --no-bgm \
  --no-subs \
  --no-broll \
  --split-screen \
  --dynamic-split \
  --split-trigger face \
  --face-detector yolo \
  --use-dlp-subs
```

## 📂 Project Structure

```text
opensource-clipping/
├── main.py                  # CLI entry point
├── scripts/
│   ├── run_upload.py        # YouTube auto-uploader CLI
│   └── run_fb_upload.py     # Facebook Pages Reels uploader CLI
├── pyproject.toml           # Dependencies & metadata
├── .env.sample              # API key template
├── .gitignore
├── README.md                # English docs
├── docs/
│   └── README_ID.md         # Indonesian docs
├── clipping/
│   ├── config.py            # Master configuration & argparse
│   ├── engine.py            # Download → Transcribe → Gemini AI
│   ├── diarization.py       # Pyannote speaker diarization
│   ├── metadata.py          # QA metadata normalization
│   ├── runner.py            # Pipeline orchestrator
│   └── studio/              # Video render engine modules
├── extension/
│   ├── uploader/
│   │   ├── facebook/
│   │   └── youtube/
│   ├── agent/starwish/
│   ├── compat/
│   └── other/youtube_tracker/
└── web/                     # Web Studio
```

The [integration guide](extension/README.md) lists the current commands and opt-in legacy imports. Tracker opens an existing database at the old path. New databases live under `extension/other/youtube_tracker/data/`.

## 📊 Results

| 1 video 9:16 | 1 video split from youtube shorts link |
|:---:|:---:|
| <a href="https://www.youtube.com/shorts/hTtU4iI-aKA"><img src="https://img.youtube.com/vi/hTtU4iI-aKA/0.jpg" width="250"></a><br><br>[**Watch Example**](https://www.youtube.com/shorts/hTtU4iI-aKA)<br>*(Standard 9:16 Auto-Framing)* | <a href="https://www.youtube.com/shorts/RnoJqC8Yur4"><img src="https://img.youtube.com/vi/RnoJqC8Yur4/0.jpg" width="250"></a><br><br>[**Watch Example**](https://www.youtube.com/shorts/RnoJqC8Yur4)<br>*(Split-Screen Podcast Mode)* |

## 🔄 Pipeline Flow

```mermaid
graph LR
    A[Video URL] --> B[Download Video]
    B --> C[Whisper Transcription]
    C --> D[Gemini AI Analysis]
    D --> E[Metadata QA]
    E --> F[Render Loop]
    F --> G[Face-Track Crop]
    F --> H[B-Roll + BGM]
    F --> I[ASS Subtitles]
    F --> J[Hook + Glitch]
    G & H & I & J --> K[Final MP4 + Thumbnail]
```

## 📤 Output

For each clip, the pipeline creates an `outputs/` directory and generates:

| File | Description |
|---|---|
| `outputs/highlight_rank_N_ready.mp4` | Final rendered clip with subtitles, B-roll, BGM |
| `outputs/thumbnail_rank_N.jpg` | Auto-generated thumbnail with title text |
| `outputs/render_manifest.json` | Manifest with metadata for all clips |
| `outputs/metadata_preview.json` | Gemini-generated metadata (titles, tags, captions) |

## 🎵 Font Styles

| Style | Main Font | Emphasis Font | Best For |
|---|---|---|---|
| `HORMOZI` | Montserrat | Anton | Business / motivational |
| `STORYTELLER` | Inter | Lora | Narrative / storytelling |
| `CINEMATIC` | Roboto | Bebas Neue | Film / dramatic |
| `DEFAULT` | Montserrat Black | Montserrat Medium | General purpose |

## 📺 Auto-Upload to YouTube

The project now includes a standalone YouTube auto-uploader with scheduling support!

Run the commands below from the repository root. Relative paths such as
`.credentials/` and `outputs/` are resolved from your working directory.

1. Place your configured `youtube_token.json` file inside the `.credentials/` directory.
2. After the rendering process finishes, the script will automatically read from the generated `outputs/` directory (e.g., `outputs/render_manifest.json` and the final videos). Simply run the uploader:
   ```bash
   # Basic run (24-hour interval, Asia/Makassar timezone)
   python scripts/run_upload.py

   # Or run with custom arguments (example):
   python scripts/run_upload.py --interval-hours 12 --tz-name "Asia/Jakarta"
   ```
3. To run a test with only the first video, use `python scripts/run_upload.py --test-mode`. Run `python scripts/run_upload.py --help` to see all scheduling and timezone options.

## 📘 Auto-Upload to Facebook Pages (Reels)

The project also includes a standalone Facebook Pages Reels uploader with native scheduling support via the Meta Graph API!

Run the commands below from the repository root.

**Prerequisites:**
- A Facebook Page Access Token (long-lived) with `pages_manage_posts` and `pages_read_engagement` permissions.
- Set `META_PAGE_ID`, `META_PAGE_ACCESS_TOKEN`, and `META_GRAPH_VERSION` in your `.env` file.

**How it works:**
1. Validates your Page Access Token against the Graph API.
2. Reads existing scheduled posts to determine the next available time slot.
3. Uploads each clip as a Reel: create session → upload binary → poll processing → publish/schedule.
4. First clip publishes immediately if no queue exists; subsequent clips are scheduled at 5-hour intervals (configurable).
5. If any step fails, the batch **stops immediately** (no fallback to instant publish).

```bash
# Basic run (reads .env for META_PAGE_ID & META_PAGE_ACCESS_TOKEN)
python scripts/run_fb_upload.py

# Test mode — only upload the first clip
python scripts/run_fb_upload.py --test-mode

# Custom interval (3 hours between videos)
python scripts/run_fb_upload.py --interval-hours 3

# See all options
python scripts/run_fb_upload.py --help
```

| Argument | Default | Description |
|---|---|---|
| `--manifest-file` | `outputs/render_manifest.json` | Input manifest from clipping pipeline |
| `--result-file` | `outputs/fb_upload_results.json` | Output JSON trace file |
| `--updated-manifest` | `outputs/render_manifest_fb_uploaded.json` | Updated manifest with upload status |
| `--tz-name` | `Asia/Makassar` | Timezone for scheduling (IANA format) |
| `--interval-hours` | `5` | Gap between scheduled uploads (hours) |
| `--test-mode` | `false` | Upload only the first video |

## 🧹 Disk Cleanup

Since the pipeline downloads full source videos and creates intermediate files (wav, chunks, transcripts), the `outputs/` and `uploads/` directories can grow very large over time. 

We provide a simple bash script to safely clean up all temporary files while preserving your final generated clips and job history (`jobs.json`):

```bash
bash cleanup.sh
```

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/chart?repos=naufalrizqullah/opensource-clipping&type=date&legend=top-left)](https://www.star-history.com/?repos=naufalrizqullah%2Fopensource-clipping&type=date&legend=top-left)

## ❤️ Support & Contributing

Feel free for contributing, support, stars, fork, likes, etc. Any feedback is greatly appreciated to keep this open-source project growing!

<p align="center">
  <a href="https://saweria.co/NaufalRizqullah17"><img alt="Dukung melalui Saweria" src="https://img.shields.io/badge/Saweria-Dukung%20Saya-orange?style=flat"></a>
  &nbsp;
  <a href="https://ko-fi.com/naufalrizqullah"><img src="https://ko-fi.com/img/githubbutton_sm.svg" alt="Support me on Ko-fi"></a>
</p>

## 📄 License

Open source. Feel free to use, modify, and distribute.
