# 🎬 OpenSource Clipping — Wiki

Welcome to the **OpenSource Clipping** wiki! This is the central hub for all documentation related to the project.

**OpenSource Clipping** is an open-source AI-powered content factory that transforms long-form videos into cinematic short-form highlights with hook teasers, karaoke subtitles, and auto-thumbnails.

## Managed jobs

Use [Managed Studio](../docs/managed-studio.md) on the managed server to sign in
with an access key, view your daily job allowance and history, preview clips
and download results. The browser uses the same v1 endpoints as other clients.

The [offline credit sandbox](../docs/managed-billing.md) covers reservations,
settlement, usage estimates and marketplace access. All credit events use
test units and stay in the managed backend.

The [managed HTTP guide](../docs/managed-api.md) covers authenticated uploads,
approved direct MP4 URLs, polling, cancellation, downloads and restart recovery.
Run the single-worker service separately from Studio. Its private files and
SQLite queue stay outside the standalone Python package.

Operators can [trace a job and restore a snapshot](../docs/managed-operations.md)
using the local CLI. A worker with the wrong core version now stops at startup
before it can claim a pending job.

## Python API

The [Starwish adapter](../extension/agent/starwish/ADAPTER.md) also uses the v1 request,
result and error types. Its workspace keeps the original metadata, transcript and archive formats.

After [installing the local wheel](../docs/packaging.md) or setting up a checkout, import `ClipRequest`, `ExecutionContext` and `ClippingEngine`
from `clipping`. Call `ClippingEngine().run(request, context=context)` for one URL
or a trusted local MP4. Give each job a unique ID under a shared `work_dir`.
Use `result.clips` for verified files and `result.manifest_path` for the uploader.
The CLI and the Studio worker use the same engine through thin channel
adapters. Channel-only options and credentials stay in `ExecutionContext` and
are never serialized into `ClipRequest`. The README includes a runnable
pattern and the development plan documents progress, cancellation and partial
results.

---

## 📚 Table of Contents

| # | Page | Description |
|---|---|---|
| 1 | **[Home](Home)** | You are here — project overview and navigation |
| 2 | **[Getting Started](Getting-Started)** | Installation, prerequisites, API keys setup |
| 3 | **[CLI Reference](CLI-Reference)** | Full list of all command-line arguments |
| 4 | **[Face Tracking & Auto-Framing](Face-Tracking-and-Auto-Framing)** | How AI face detection and camera tracking works |
| 5 | **[Podcast Modes](Podcast-Modes)** | Split-screen & camera-switch for multi-speaker content |
| 6 | **[Hook V2 & Segment Trimming](Hook-V2-and-Segment-Trimming)** | Multi-hook intros and AI-driven clip trimming |
| 7 | **[Subtitles & Typography](Subtitles-and-Typography)** | Karaoke subtitles, font styles, kinetic text |
| 8 | **[BGM & Audio](BGM-and-Audio)** | Background music, ducking, and audio settings |
| 9 | **[Video Quality & Rendering](Video-Quality-and-Rendering)** | Resolution, bitrate, sharpening, encoder tuning |
| 10 | **[YouTube Auto-Upload](YouTube-Auto-Upload)** | Automated uploading with scheduling support |
| 12 | **[Google Colab Guide](Google-Colab-Guide)** | Running the pipeline on Google Colab (free GPU) |
| 13 | **[Troubleshooting & FAQ](Troubleshooting-and-FAQ)** | Common errors, fixes, and frequently asked questions |
| 14 | **[Contributing](Contributing)** | How to contribute, report issues, and support the project |
| 15 | **[YouTube API Setup Guide](YouTube-API-Setup-Guide)** | Step-by-step guide to create OAuth credentials for auto-upload |
| 16 | **[Facebook Reels Uploader](Facebook-Reels-Uploader)** | Automated Reels uploader and scheduler for Facebook Pages |
| 17 | **[YouTube Tracker](YouTube-Tracker)** | Local playlist snapshot tracker for clipping source material |

---

## ✨ Key Features at a Glance

- 🤖 **AI Transcriber** — Word-level transcription using multilingual Faster-Whisper medium
- 🧠 **AI Content Curator** — Google Gemini analyzes context and picks the most viral moments
- 🎯 **Smart Auto-Framing** — Face-tracking via MediaPipe / YOLOv8 with smooth pan and anti-jitter
- 🎬 **Cinematic Teaser Hook** — 3-second hook with dark overlay and TV Glitch transition
- 📝 **Karaoke Subtitles** — Word-by-word highlighted `.ASS` subtitles (Hormozi / Veed style)
- 🎥 **B-Roll Integration** — Auto-fetches contextual stock footage from Pexels
- 🎙️ **Podcast Split-Screen** — Auto speaker diarization with top-bottom split layout
- 📤 **Auto YouTube Upload** — Upload with scheduling and full metadata support
- 📐 **5 Aspect Ratios** — `9:16`, `16:9`, `1:1`, `3:4`, `4:5`
- 🌐 **Bilingual Web Studio** — The GitHub Pages Studio opens in English; choose Indonesian from the sidebar's Language selector. The browser remembers the choice across Studio pages and reloads.

## 🔄 Pipeline Flow

```
Video URL → Download → Whisper Transcription → Gemini AI Analysis → Metadata QA → Render Loop
                                                                                      ↓
                                                            Face-Track Crop + B-Roll + BGM + Subtitles + Hook
                                                                                      ↓
                                                                              Final MP4 + Thumbnail
```

## 📊 Results

| 1 video 9:16 | 1 video split from YouTube Shorts link |
|:---:|:---:|
| <a href="https://www.youtube.com/shorts/hTtU4iI-aKA"><img src="https://img.youtube.com/vi/hTtU4iI-aKA/0.jpg" width="250"></a><br>*(Standard 9:16 Auto-Framing)* | <a href="https://www.youtube.com/shorts/RnoJqC8Yur4"><img src="https://img.youtube.com/vi/RnoJqC8Yur4/0.jpg" width="250"></a><br>*(Split-Screen Podcast Mode)* |

---

## 🔗 Quick Links

- [GitHub Repository](https://github.com/NaufalRizqullah/opensource-clipping)
- [Changelog](https://github.com/NaufalRizqullah/opensource-clipping/blob/main/CHANGELOG.md)
