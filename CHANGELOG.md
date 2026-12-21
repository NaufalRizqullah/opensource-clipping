# Changelog

All notable changes to the **OpenSource Clipping** project will be documented in this file.

**The Standard Structure (SemVer)**
- **Major (X.y.z)**: Incremented for incompatible API changes (breaking changes).
- **Minor (x.Y.z)**: Incremented for new functionality introduced in a backward-compatible manner.
- **Patch (x.y.Z)**: Incremented for backward-compatible bug fixes or minor patches.


## [v1.18.0]

- Added optional YouTube replay peaks to AI highlight selection across all layouts. The AI uses the transcript alone when replay data is unavailable. Disable hints with `--no-replay-heatmap` or the matching Web Studio, notebook, Python or Starwish setting.

- Added [Gaming Mode](README.md#gaming-mode) to the CLI, Python API, Web Studio and Managed Studio. The `gaming-split` layout places the webcam above centered gameplay in a 9:16 clip.
  - Detect a stable webcam on either side with MediaPipe or YOLO, or select the area manually with the [crop preview](docs/studio/gaming-crop.html). If detection is inconclusive, the clip uses a centered 9:16 crop.
  - Start with 35% webcam, 65% gameplay and a 1:1 game crop. Adjust the split with `--top-ratio`, match the webcam's aspect ratio with `--auto-facecam-height`, or use `--game-crop 3:4` for a tighter view.
  - Subtitles follow the boundary between the webcam and gameplay. Standard 9:16 clips and clips without a detected webcam keep their usual subtitle position. Use `--no-subs` or set `USE_SUBTITLES = False` in the Kaggle notebook to omit captions.
  - Inspect face detections and both crop regions with `--dev-mode`. Save the preview and vertical clip separately with `--dev-mode-with-output` or side by side with `--dev-mode-with-output-merge`.
  - Try the [Gaming Split notebook for Kaggle](notebooks/opensource-clipping-gaming.ipynb) or see the CLI examples and visual comparisons in [English](docs/GAMING_MODE.md) and [Indonesian](docs/GAMING_MODE_ID.md).

## [v1.17.9]

- Restored the opt-in default for local vLLM in the [Kaggle Studio notebook](notebooks/kaggle-studio-server.ipynb). Cloud providers and existing endpoints skip local setup. The offline CI job now checks the Studio and CLI notebooks.

- Managed Studio now shows the account's upload duration limit when the credit sandbox is enabled. Limits such as 90 seconds are displayed exactly. Server-side quotas and billing are unchanged.

- Added [managed server operations](docs/managed-operations.md) for per-attempt queue and stage timings, sampled process memory, private job traces and verified offline backup and restore. The single worker refuses to start when pending jobs require another core version. Existing databases gain a separate attempt table on startup.

- Added an opt-in [managed credit sandbox](docs/managed-billing.md). Atomic source-minute reservations, settlement and release share the job database. Owner-scoped reports include measured usage and optional cost scenarios. Marketplace access is separate from Studio credits. No payment provider is connected.

- Added [Managed Studio](docs/managed-studio.md) at `/studio/` on the managed server, with access-key sign-in, account history, a daily job limit, playback and private downloads. The default is 10 accepted jobs per account per UTC day. Operators can set `daily_jobs` in `OSC_MANAGED_LIMITS`. Existing queues migrate on startup. The original Studio keeps its own backend and shares the progress display.

- Added an opt-in [managed HTTP API](docs/managed-api.md) with owner-scoped MP4 uploads, approved direct URLs, a persistent SQLite queue, idempotent job submission, progress, cancellation, private downloads and retention. A single worker reconciles saved renders after restart. Existing Studio routes remain unchanged.

- Starwish now uses the Python v1 clipping contracts for acquired MP4s, manual cuts, automatic highlights and saved edits. The workspace verifies delivered files and archive members. The three package profiles now include checksum-verified contracts alongside the shared media modules.

- Added a local Python wheel for the shared engine and CLI with explicit package contents, a single development version, and separate media and processing extras. Use `[runtime]` for automatic clipping. The full checkout can still use `requirements.txt`. See [packaging](docs/packaging.md).

- Moved Facebook and YouTube uploaders, YouTube Tracker and Starwish into `extension/`. The upload launchers remain in `scripts/`. Update direct script paths and see `extension/README.md` for legacy imports via `extension/compat/`. Tracker keeps existing SQLite files in place and stores new databases inside the extension. Starwish's workspace manifest, checksums and build profiles are unchanged.
- Fixed the YouTube rescheduler's helper imports and Tracker's two playlist refresh routes. Uploader help and manifest readers work without platform SDKs.
- CLI render failures preserve the source for retry. Studio lists only verified MP4s, including partial and cancelled jobs, and reports diarization before render progress.
- The CLI and Studio worker now run the same `ClippingEngine` pipeline. CLI options, uploads, `reuse_job_id`, cookies, caches and Studio paths are carried by channel adapters; Studio keeps its queue, progress, partial results and diagnostics. One download, transcription, analysis and render per clip is covered by offline parity tests.
- Added the synchronous Python API with validated requests, per-job configuration, progress, cooperative cancellation, and verified local clip artifacts. The existing runner still returns a list of manifest rows.
- Python API and Studio jobs keep temporary render files and transitions in their own directories. Video scaling now uses the current job's settings without changing the process environment.
- Studio now passes a job's LiteLLM API key directly to its provider call. Job history, validation errors and API responses omit the key. Startup removes previously saved LiteLLM credentials from job snapshots. Restart the backend to apply the cleanup and rotate any keys exposed through older history or backups.

## [v1.17.8]

- Starwish agent `0.57.1` hardens the three package profiles. The builders check shared modules and Linux entry points, exclude unrelated files, pin Python wheels by SHA-256, and enforce the 14 GB install budget. Input schemas now match the enabled AI providers and reject conflicting options. All GPU job sizes count source acquisition against the same ten-minute budget.

- Studio and Starwish agent `0.57.0` share the active-speaker timeline in `clipping/speaker_core.py`. Studio indexes speaker changes once per render for both face detection and camera selection. Starwish uses the same frame boundaries for automatic voice matching and manual speaker focus. Ending one of two overlapping turns for the same speaker no longer drops the remaining turn.

- Studio and Starwish agent `0.56.0` use one YouTube JSON3 parser in `clipping/subtitle_core.py`. It keeps the last update at each start time, ends rolling captions at the next line and resolves word boundaries in milliseconds before converting to seconds. Studio estimates missing word times between known boundaries. Starwish keeps the sentence static when individual offsets are unreliable.

- Studio and Starwish agent `0.55.0` share Advanced Typography in `clipping/typography_core.py`. Both renderers use the same font and emphasis rules, word wrapping, bounce and stagger animations, and karaoke colours. Each keeps its font measurements and timing. Both advanced text flags remain off by default.

- Studio and Starwish agent `0.54.0` share sharpening, frame-based edge glow and transition filters in `clipping/video_effects_core.py` and `clipping/hook_core.py`. The glow overlay covers the final partial frame. Hook timing and audio are unchanged.
- Fixed Studio's final edge glow pass writing MPEG-TS to an MP4 file and re-encoding AAC. It now preserves the original video timestamps and copies the audio into MP4.

- Studio and Starwish agent `0.53.0` share five aspect ratios, even output dimensions, ASS font sizes, margins and word emphasis scales in `clipping/render_layout_core.py`. Each renderer keeps its source sizing and rounding rules. The isolated YouTube tool can parse caption timestamps without loading the render layout.

- Studio and Starwish agent `0.52.0` share watermark anchors, logo scaling and alpha handling in `clipping/watermark_core.py`. Studio caches the prepared overlay per frame size. The agent ships the shared module with its SHA-256 checksum and keeps its existing padding, logo fit and attachment checks.

- Studio and Starwish agent `0.51.0` share camera deadzones, smoothing and crop interpolation in `clipping/framing_core.py`. Studio hybrid, split-screen and camera switch retain their own tracking and zoom settings. Starwish keeps the 8% dynamic split deadzone, immediate resets on camera cuts and optional face tracking.

- Studio and Starwish agent `0.50.0` share thumbnail frame selection and font-aware title layout in `clipping/thumbnail_core.py`. Titled covers use the earlier of five seconds and the midpoint of the retained main footage, excluding hooks and narration. Short clips no longer depend on a frame at five seconds. Studio keeps its configured font and Starwish uses each preset's title face.

- Studio and Starwish agent `0.49.0` share narration guidance, frame timing and audio alignment in `clipping/voiceover_core.py`. Studio uses the retained dialogue and keeps its half-second pause even when the waveform ends early. Starwish keeps local Supertonic 3 speech, manual scripts and saved narration.

- Studio and Starwish agent `0.48.0` share frame-based B-roll timing through `clipping/broll_core.py`. Studio resumes footage across trimmed gaps and accepts B-roll in camera-switch mode. Starwish keeps cutaways out of the narration card and restores their dialogue position when the intro changes.

- Studio and Starwish agent `0.47.0` share segment validation, frame boundaries and audio cuts through `clipping/trim_core.py`. Studio encodes the main dialogue once across retained segments. Starwish reuses source timestamps for saved edits and removes cut words from both burned captions and SRT. Silence trimming remains off by default on Starwish.

- Studio and Starwish agent `0.46.0` share Hook V2 selection and frame timing in `clipping/hook_core.py`. Studio encodes the intro audio in one pass to prevent timing drift across cuts. Starwish retains distinct transcript picks, four-frame flashes with sound and saved intro order. The existing package preparation command now includes both shared modules.

- Studio and Starwish agent `0.45.0` share JSON3 cleanup, word grouping and karaoke timing in `clipping/subtitle_core.py`. Studio now handles annotations across JSON3 fragments. Starwish keeps untimed sentences intact and leaves pauses unhighlighted. Run `python starwish/prepare_core.py` before packaging the default agent. Manual and provider builds stage the module automatically.

- Starwish agent `0.44.0` reuses Studio's dynamic split rules and loads the shared layout, BGM, bitrate, PNG watermark and edge glow modules once per process. Manual, full and provider workspace builds verify their core modules against one pinned revision and SHA-256 manifest.

- Starwish agent `0.43.0` accepts 1–30 automatic highlights, default 1. Manual cuts stay at 1–3. Larger jobs score candidates in groups and check time, disk and provider limits. Ranks after the third ship in `clips_extra.zip`, including on replay. Metadata records any shortfall. The renderer also holds the last source frame through its intended duration on low-frame-rate inputs.
- Starwish agent `0.42.0` keeps local Qwen as the default. A new opt-in build lets operators enable Gemini, NVIDIA NIM, vLLM and LiteLLM for highlight selection and other text-based editing tasks. The harness restricts models and credential destinations. Replay and manual-only builds keep their existing behavior.

- Starwish agent `0.41.0` accepts public Google Drive video files, TikTok videos and Instagram Reels or single video posts through the Studio `url` and `source` fields. A separate downloader without account credentials transfers verified MP4 parts to the existing Whisper, Qwen and manual render pipeline. The original `youtube_url` and MP4 inputs remain supported.
- Starwish agent `0.40.0` adds `subtitle_source` (auto, youtube or whisper), Studio's `use_dlp_subs` switch, four Whisper model sizes and CPU/CUDA selection. The default still prefers YouTube captions with a local medium model on auto as fallback. Other models download only when needed. Metadata records the actual transcription device and precision.
- Fixed a short video tail on Starwish renders without a hook when a final caption and the audio reached the end of the source.
- Starwish agent `0.39.0` supports `words_per_sub` (1–15 timed words per cue, default 5) and `hook_v2_items` (2–6 excerpts per teaser, default 3). Hook V2 remains opt-in and can use fewer distinct moments. Replay can regroup subtitles while preserving saved edits.
- Starwish agent `0.38.0` selects 1–3 highlights from an attached MP4 without `ranges` using the same full-transcript Qwen selection as YouTube. The default is one. For the previous fixed MP4 cut, explicitly pass `"ranges": [{"start": 0.2, "end": 59.6}]`. Silent videos need manual ranges.

## [v1.17.7]

- Starwish agent `0.37.0` adds opt-in `video_encoder: nvenc` for H.264 MP4 exports with automatic libx264 fallback. CPU remains the default and handles lossless CRF 0. Each clip records the requested encoder, actual encoder and any fallback reason.
- Starwish agent `0.36.0` adds `1440`, `2160` and `"source"` to `render_height` for MP4 and thumbnail exports. Source mode uses the input video's short edge with the requested aspect ratio. Export and YouTube download defaults remain 1080p.
- Starwish agent `0.35.0` adds opt-in `voiceover` introductions. Qwen can write a short script from the edited dialogue, or the user can provide one. Local Supertonic 3 speech plays after any hook over a still with a waveform and edge glow. The original clip, SRT and B-roll follow the measured introduction duration. Reuse preserves the script.
- Starwish agent `0.34.0` adds opt-in `speaker_focus.auto` for 9:16 camera switching and dimming. CPU Sortformer diarization runs on the original audio. MediaPipe lip motion selects the visible side per shot. Ambiguous intervals retain the visual layout. Saved turns can be replayed or overridden.
- Starwish agent `0.33.0` adds optional 9:16 `speaker_focus` for supplied, source-timed speaker turns. Use `switch` to follow the active side or `dim` to shade the listener. Both modes preserve the visual layout during ambiguous turns and work with saved edits. Automatic audio diarization is still pending.
- Starwish agent `0.32.0` matches dialogue loudness to the edited clip when mixing background or ducking music. Per-clip EBU R128 measurements, gain and output levels are recorded in `bgm_loudness`. Set `bgm_normalize` to false to retain the previous mix. Music remains off by default.
- Starwish agent `0.31.0` adds `bgm_mood` on new jobs. Qwen can choose a music category per clip from the edited dialogue, or you can specify one of five Studio categories. The Studio picker selects a verified track. Reuse keeps the saved filename. Music remains off by default.
- Starwish agent `0.30.0` adds `bgm_track` for 15 verified Studio tracks and `bgm_volume_percent` (0–100) to manual, automatic and reused clips. Music stays off by default. Enabling music alone keeps the original Alex Morgan track at 25%. Zero volume bypasses the mixer.
- Starwish agent `0.29.0` adds pixel-based `watermark.padding` for text and PNG logos and `watermark.font_size` for text. Omitted settings keep the previous automatic sizing and 2% margin. Explicit zero padding places the watermark at the edge.
- Starwish agent `0.28.0` supports a static PNG watermark with transparent pixels, adjustable size, opacity and position on manual, automatic and reused clips. Attach the PNG again to replay a saved logo.
- Starwish agent `0.27.0` adds CPU export controls for CRF, x264 preset, bitrate limit and scaling. Existing jobs keep CRF 20, veryfast, uncapped encoding and FFmpeg's default scaler. Reuse preserves saved settings and recalculates automatic bitrate limits when the output resolution changes.
- Starwish agent `0.26.0` adds optional `video_sharpen` and `edge_glow` to new and reused renders. Both default to off. The Studio glow generator supports `smooth`, `default`, and `full` modes. The effect spans hooks, B-roll and the main clip without changing the audio or subtitle timeline.
- Starwish agent `0.25.0` adds opt-in Studio typography for main captions (`advanced_text`) and intros (`advanced_text_hook`). Plain mode reveals timed words with keyword animations. Karaoke keeps its active-word highlight. Saved renders can reuse or override the per-clip `typography_plan` without model inference. SRT timing and text stay unchanged.
- Starwish agent `0.24.0` drafts YouTube titles, descriptions and tags plus English and Indonesian TikTok copy in `metadata_preview.json`. Automatic highlights include drafts by default. Set `social_metadata` to enable them on manual intervals or disable them for automatic highlights. Reused renders preserve saved drafts.
- Starwish agent `0.23.0` adds the Studio `DEFAULT` and `STORYTELLER` subtitle and thumbnail presets for new clips, individual ranges and saved renders. New jobs still use `CLASSIC` when no style is specified.
- Starwish agent `0.22.0` can render the original MP4 again using saved `metadata.json` and `transcript.json`. Enable `reuse` to change render settings while preserving the selected clips, hooks, cuts and B-roll placement without running Qwen or Whisper.

## [v1.17.6]

- Starwish agent `0.21.0` selects Hook V2 excerpts together and can return fewer than three when dialogue repeats or suitable moments are too close.

- Starwish agent `0.20.0` adds dialogue-based Qwen placement for attached B-roll. Clip metadata records the selected dialogue and output times, or a reason for skipping the insert.
- Starwish agent `0.19.0` adds an optional attached MP4 as a 3–5 second visual cutaway. The source audio and captions continue during the insert.
- Starwish clip metadata now counts the subtitles actually exported to SRT, including after hook edits and millisecond rounding.
- Starwish agent `0.18.0` adds an opt-in three-part Qwen teaser (`hook_v2`) with synchronized dialogue, framing and captions. Each excerpt lasts 3–6 seconds and ends with a four-frame white flash and a short rising sound, including the cut to the main clip. A manual hook remains available.
- Starwish agent `0.17.0` adds opt-in Qwen silence trimming for selected ranges and automatic highlights. Each clip records its retained source intervals and exports subtitles on its edited timeline.

## [v1.17.5]

- Starwish agent `0.16.0` adds a job-wide `subtitle_mode` for manual and automatic clips. Choose `karaoke` (default), `plain` for static text, or `off` for a clean video. Each clip with captions still includes its timed SRT.

## [v1.17.4]

- Starwish agent `0.15.1` interpolates portrait and panel crops on each output frame within a shot. Its configurable `track_deadzone` defaults to 8% of the full portrait crop width. Layout changes and detected camera cuts switch immediately, including cuts between two shots with the same layout. Studio's visual dynamic split now samples faces at detected cuts and keeps tracking within each shot.

- Starwish agent `0.15.0` adds opt-in visual dynamic split for 9:16 podcasts. One face fills the frame. Two or more distinct faces trigger two stacked panels. Studio and the agent share the layout decision rule.

- Starwish agent `0.14.1` rechecks low-confidence faces at closer scales during opt-in portrait tracking. A larger weak detection on a studio display no longer takes priority over a confidently detected participant.

- Starwish agent `0.14.0` adds opt-in CPU face tracking for 9:16 manual and automatic clips. Gameplay uses a fixed center crop by default. The teaser and thumbnail follow the same source framing.

- Starwish agent `0.13.0` adds an optional clip-relative opening teaser with its original dialogue, timed subtitles and a short visual glitch. Background music plays continuously across the cut.

- Starwish agent `0.12.0` adds opt-in `background` and `ducking` music for manual and automatic clips. Both use the same Studio track at 25% base volume.

- Starwish agent `0.11.0` accepts `watermark.opacity` from 1 to 100 percent. The default is 70 percent.

- Starwish agent `0.10.0` exports MP4s and thumbnails at 1080p by default. Set `render_height` to 720, 480 or 360 for a smaller output across all five aspect ratios.

- Starwish agent `0.9.0` supports an optional, positioned text watermark on manual and automatic video clips.

- Starwish agent `0.8.0` accepts a job-wide `ratio` for manual and automatic clipping. Video, subtitle layout and thumbnails support the five Studio aspect ratios, with 9:16 as the default.

- Starwish agent `0.7.2` selects automatic highlights with Qwen3-4B Q4_K_M and CUDA llama.cpp, shares the render build's CUDA libraries, and checks the workspace against a 14 GB setup budget.

- Starwish agent `0.7.1` supports a separate manual-range T4 build with the same typography, audio and Whisper fallback. It installs the CUDA libraries directly and omits the automatic highlight model and its runtime.

- Starwish agent `0.7.1` uses the Studio portrait font size, margins, wrapping, outline, shadow and standard yellow karaoke highlight for HORMOZI and CINEMATIC subtitles.

- Starwish agent `0.7.0` adds HORMOZI and CINEMATIC subtitle presets and JPEG covers with each Qwen highlight title. Manual ranges can reuse a saved title and set their own preset.

- Starwish agent `0.6.0` accepts `clips` from 1 to 3 for automatic YouTube selection, defaulting to one. The ranked clips have separate media and subtitles. Metadata reports the requested and returned counts and explains a shortfall.

- Starwish agent `0.5.10` feeds video through an ordinary pipe and gives FFmpeg a seekable audio file. While the audio occupies tool disk, the first MP4 parts stay in memory. Workspace setup gives uv a 360-second HTTP timeout for large downloads.

- Starwish agent `0.5.9` transfers YouTube MP4s in 32 MiB parts. The workspace verifies the assembled file against the tool's SHA-256 before rendering. An exact-height request can stream-copy separate direct YouTube tracks into the parts.

- Starwish agent `0.5.8` compares complete video/audio choices against the tool's available disk before downloading. The CPU check reports measured or estimated sizes and the peak staging space for each resolution.

- Starwish agent `0.5.7` pins yt-dlp to `2026.11.23`. Its private downloader can inspect the selected audio and video formats on CPU using the same settings as the render job.

- Starwish agent `0.5.6` uses the same checksum-verified Deno 2.9.8 release as Kaggle for its private YouTube tool. The tool reports the detected runtime and whether yt-dlp has a cookie header for the requested watch URL.

- Starwish agent `0.5.5` caps YouTube sources at 1080p by default. Set `source_height` to 1440 or 2160 for higher resolutions. Source diagnostics report the configured JavaScript runtime, package versions, and sanitized yt-dlp warning categories.

- Starwish agent `0.5.4` chooses the highest available YouTube resolution with audio, including non-MP4 sources and separate tracks. The private tool logs sanitized format summaries and delivers an MP4 to the workspace.

- Starwish agent `0.5.3` reports the FFmpeg process exit code and recognized error messages for failed YouTube post-processing. The private tool also reports media sizes and free temporary disk space. It discards raw stderr, URLs and cookie headers.

- Starwish agent `0.5.2` uses the private tool VM's system and runtime CA bundles for YouTube downloads and caption requests, with certificate and hostname verification enabled.

- Starwish agent `0.5.1` requires a Netscape-format creator credential for its private YouTube downloader. The T4 receives the public video and cleaned captions. Both automatic and manual YouTube requests use this source.

- Starwish agent `0.5.0` selects one 20–60 second highlight when a YouTube URL is supplied without ranges. Qwen3-4B-AWQ reads the full caption or Whisper transcript in overlapping windows on the job's T4. The clip metadata includes the title, selection reason, source timestamps, score and number of windows evaluated.
- To reproduce the earlier URL-only result, send the explicit range `0.2` to `59.6` seconds. MP4 attachments still use that range by default.

## [v1.17.3]

- Starwish agent `0.4.1` removes YouTube speaker markers, bracketed captions such as `[music]` and `[ __ ]`, and music symbols from the transcript and rendered subtitles. Spoken words keep their source timings.

## [v1.17.2]

- Starwish agent `0.4.0` requests an NVIDIA T4 and uses multilingual Whisper medium. The agent and CLI default to automatic device selection with FP16 on CUDA and INT8 on CPU. Starwish records the detected backend in caption metadata.

- Starwish agent `0.3.0` renders subtitles from YouTube captions or CPU Faster-Whisper. Each captioned clip includes an SRT timed from the start of that clip. The shared transcript records the source timeline and coverage, and the clip manifest identifies the caption source, language and word timing used.
- Fixed a CPU transcription failure on Starwish when PyAV rejected the `metadata_errors` argument. Faster-Whisper now receives normalized audio samples directly from the WAV generated by FFmpeg.

## [v1.17.1]

- The Starwish CPU agent accepts one to three source time ranges and returns a video and thumbnail for each, with their absolute timestamps in a shared JSON manifest. Requests that omit ranges retain the original 0.2–59.6 second clip.

## [v1.17.0]

- Added a review-stage Starwish CPU agent package for rendering a fixed portrait clip, with a synthetic MP4 fixture and a testing guide.

## [v1.16.15]

### Changed
- **Repository layout**: Moved the YouTube and Facebook CLI launchers to `scripts/` and the Indonesian guide to `docs/README_ID.md`. Updated documentation links, project trees, and commands. Run uploader commands from the repository root; relative input and output paths retain their existing meaning.

### Removed
- **Unused upload safety configuration**: Deleted `upload_safety.json` because the retired safety feature no longer reads it. Removed its directory guide and active file references from documentation and CLI messages.

### Fixed
- **Uploader launchers**: Added repository import setup for direct execution from `scripts/` and deferred uploader imports so `--help` works without upload SDKs. Removed the stale import of the deleted YouTube safety module and unsupported backend arguments. Retired safety flags now stop with an explanatory error. Added offline CLI regression tests.

## [v1.16.14]

### Changed
- **Dependency file layout**: Kept the base `requirements.txt` at the repository root and moved specialized pip profiles and Kaggle constraints into `requirements/`, preserving filenames and package versions. Updated setup helpers, notebooks, tests, README guides, and Wiki references. Base installation remains `pip install -r requirements.txt`; the Kaggle profile includes it through `-r ../requirements.txt`. Added a directory guide describing each profile.

## [v1.16.13]

### Added
- **Cookie file paths in CLI notebooks**: Quick Start and Lib expose `YOUTUBE_COOKIES_FILE`, defaulting to `OSC_YOUTUBE_COOKIES_FILE`, for a Netscape cookie export uploaded to Colab or attached as a private Kaggle Input. Explicit paths take priority and are checked before use; leaving the setting empty preserves automatic detection. Added usage instructions and regression coverage for both notebooks.
- **vLLM alternative in CLI notebooks**: Quick Start and Lib now select Gemini (default) or vLLM, with endpoint/model/context/token/timeout settings and optional Colab/Kaggle Secrets. `START_LOCAL_VLLM=True` reuses the GPU preflight, temporary storage, Python 3.12 bootstrap, separate application/server environments, startup, evaluation, and managed stop helpers. Local hosting uses Whisper CPU/int8; external servers keep the user's Whisper settings. vLLM runs enable transcript chunking and do not require a Google API key. Added offline regressions and setup documentation; live notebook/GPU validation remains pending.

### Fixed
- **CLI notebook command construction**: Replaced shell continuation with a checked subprocess argument list so the provider and `--yt-cookies` reach `main.py`, including paths containing spaces. Cookie copies do not inherit read-only Input permissions.
- **Optional notebook credentials**: Missing Colab/Kaggle optional secrets no longer block setup. Only the selected cloud provider requires its key; vLLM credentials remain in the process environment.

## [v1.16.12]

### Fixed
- **Stale source video reused across runs**: `download_video` now removes the previous run's `video_asli.mp4`, its `.<lang>.json3` subtitles, `_audio.wav` and yt-dlp `.part`/`.ytdl` fragments before downloading. Previously, running the CLI on a new URL made yt-dlp skip the download ("already downloaded") and pick up the old subtitles, so clips were silently cut from the previous video. Studio job reuse and uploaded sources do not call `download_video` and are unchanged. Added regression tests.

## [v1.16.11]

- The Kaggle single-video test uses `--vllm-shortlist` to score candidate intervals across the full transcript. Only the selected interval needs editing and publishing metadata, reducing the amount of JSON the model must produce for each window.

## [v1.16.10]

- In the Kaggle full-video test, vLLM can retry an invalid clip duration with a nearby subtitle start and a choice of valid subtitle endings. The retry regenerates clip metadata and records the rejected timestamps in `ai_run_meta.json`.

## [v1.16.9]

- The Kaggle vLLM video test handles transcripts larger than the served context. Every section must finish before the CLI selects highlights. Cell 6b can retry with an existing MP4 and its captions, and records the model, coverage and chosen timestamps alongside the verified media.

## [v1.16.8]

- The Kaggle vLLM notebook includes an optional end-to-end test for one YouTube video. It checks fresh model inference, a vertical clip with audio, and its thumbnail in a separate output directory for each run.
- The single-video test accepts a private Kaggle Input with YouTube cookies for authenticated subtitle and video downloads.

## [v1.16.7]

### Added
- Studio Settings accepts YouTube cookies exported in Netscape TXT format for downloads on the connected backend. Users can replace or remove the session upload. The Studio notebook can reference an attached cookie file in place.

### Fixed
- vLLM context errors now distinguish oversized prompts from requests that can fit with a smaller output budget and retain the measured counts in job diagnostics.

## [v1.16.6]

### Changed
- The Studio and vLLM notebooks place managed Python and package installations in temporary session storage by default and report free space before Studio starts. Users can select the previous checkout locations or a smaller Studio installation with CPU Torch. GPU Torch remains the default.

## [v1.16.5]

### Fixed
- **Kaggle vLLM native imports**: Pin official TorchCodec 0.17.0 CPU wheels with checksums for the isolated Python 3.11/3.12 server environment, addressing the reported `libnvrtc.so.13` failure before model loading on the CUDA 12.9 preset. Setup now checks CLI imports after `pip check` and retains diagnostics in `logs/kaggle-vllm-import.log`; vLLM inference remains on GPU. Existing environments need setup rerun after stopping the managed server. Added mocked regression coverage and recovery instructions; runtime validation remains pending in Kaggle, with no tests or installations run on the user's PC.
- **Kaggle model switching**: Select the matching reasoning parser for recognized official Gemma 4 and Qwen3 checkpoints instead of applying the Gemma parser to every model. Other models do not inherit a parser automatically; the helper accepts an explicit parser override or `none`. Documented an experimental Qwen3 4B AWQ configuration without claiming validated T4 capacity or clip quality.

## [v1.16.4]

### Added
- **GitHub Pages Studio languages**: English (`en`, default) and Indonesian (`id`) across the Dashboard, New Job, Job Detail, Settings, and connection dialogs. The sidebar language selector remembers an explicit browser preference and updates labels, validation, statuses, and dates immediately while preserving form values, progress subscriptions, and video elements. Backend payloads, generated content, and raw server diagnostics retain their existing behavior. Added localization regression tests and usage/contributor documentation.

## [v1.16.3]

### Fixed
- **Regular Studio notebook on Python 3.13 kernels (#12)**: Reuse the shared Prepare Python 3.12 bootstrap before application setup, passing the selected interpreter and isolated bootstrap environment instead of the notebook kernel's Python. The application dependency guard remains unchanged; unsupported direct setup now points to the preparation cell. Updated Studio setup documentation and notebook regression coverage. No tests or runtime installs were executed on the user's PC; the revised notebook still needs validation in Kaggle/Colab.

### Added
- **Optional local vLLM in the regular Studio notebook**: `START_LOCAL_VLLM=True` prepares the existing separate Gemma 4 Q4 server environment, performs GPU preflight/startup and a short-transcript evaluation, and provides a managed-server stop cell. The default remains off for Gemini/NVIDIA or an existing vLLM endpoint. The supplied Kaggle T4 log confirms one successful short evaluation with the prior dedicated vLLM notebook and T4 workaround; full video/Studio validation remains pending.

## [v1.16.2]

### Fixed
- **Kaggle Gemma 4 on T4**: The supplied server log identified a Triton attention kernel requesting 96 KiB shared memory on hardware limited to 64 KiB, causing the first inference to terminate the server. Start now applies a bounded tile-size workaround in the isolated vLLM 0.32.0 server environment on SM 7.5, with source/version checks, an original-file backup and atomic/idempotent writes. Model, memory budget and single-GPU selection stay the same. Added mocked regression coverage and recovery instructions; the workaround still needs inference validation in Kaggle, and no tests were run on the user's PC.
- **vLLM failure diagnostics**: Preserve bounded per-attempt stage/HTTP-status history and the final failed stage in run metadata. An inference error followed by a failed tokenization connection no longer loses its original diagnostic context. The Kaggle eval cell now displays the server log tail on failure. Added mocked regression tests and log-retrieval instructions.

## [v1.16.1]

### Fixed
- **Kaggle vLLM bootstrap with a Python 3.13 kernel**: GPU preflight and process-control commands no longer reject the notebook's Python version. A new Prepare Python cell reuses CPython 3.12 or installs it under the checkout cache through checksum-pinned uv, then runs application/server setup using that interpreter. The kernel, system Python and dependency constraints remain unchanged. Added mocked regression coverage; execution is deferred to Kaggle at the user's request.

## [v1.16.0]

### Added
- **Self-hosted vLLM provider**: CLI and both Studio interfaces support a served model/alias and output-token budget. Operator environment configures the endpoint and optional key. Local analysis and CLI voiceover do not fall back to cloud providers. Added exact token preflight, structured JSON, temporal validation, bounded retries, and `ai_run_meta.json` provenance while retaining the legacy response-cache filename.
- **Kaggle Gemma 4 Q4 setup**: Separate server environment, pinned official QAT W4A16 model and vLLM version, managed process helper, notebook, short-transcript evaluation and opt-in live test. This is an experimental single-GPU preset; memory fit, quality and performance still require Kaggle validation. Tests were authored but not executed on the development PC at the user's request.

### Changed
- Extracted Gemini and NVIDIA transports into `clipping/providers/`, sharing the clip schema while preserving Gemini's dialect, public engine functions, retry patch points, NIM request and existing cloud fallback behavior. Added frozen schema/request contract tests.

### Fixed
- Declare the OpenAI client dependency in the main manifests so NIM works outside the Kaggle requirements. Validate credentials for the selected provider instead of requiring a Google key for every CLI job. Cache-only analysis does not require provider credentials or a reachable server; missing cache fails clearly.

## [v1.15.7]

### Fixed
- **MediaPipe render failure**: Use the pinned BlazeFace short-range model supported by the MediaPipe 0.10.21 Tasks graph. The previous full-range model could initialize but failed on its first image with a tensor box-count assertion. CLI and Studio now share a new cache filename so existing full-range files are not reused or deleted. Short-range detection may be less effective for distant/small faces; the existing YOLO option remains available.
- **Face detector validation and diagnostics**: Test inference before caching a detector, close failed candidates without hiding the original error, and record the fixed `mediapipe_model_mismatch` category without raw provider/model error text. Correct the MediaPipe image namespace used by automatic speaker counting. Added regression tests and updated both READMEs, the face-tracking Wiki page, and Kaggle troubleshooting instructions.

## [v1.15.6]

### Fixed
- **Gemini API routing**: Explicitly use the API-key Developer API and `v1beta` for transcript analysis and voiceover, including fallback models. Google GenAI SDK 3 defaults to `v1`, which caused preview-model 404 errors followed by rejection of JSON mode. Model selection, JSON schemas, CLI arguments, and the existing retry policy are preserved. Added offline tests using the real SDK request builder.
- **Gemini diagnostics**: Record the installed `google-genai` version in Studio readiness diagnostics and preserve numeric Gemini HTTP error codes in saved exception chains without response bodies or credentials.

## [v1.15.5]

### Fixed
- **Kaggle ngrok startup**: Use a full HTTP upstream URL and select HTTPS options for pyngrok's v3 Endpoints or legacy v2 Tunnels API. This prevents pyngrok 9 from constructing `http://localhost:127.0.0.1:8000`, preserves older supported SDKs, and rejects non-HTTPS public URLs.
- **Tunnel failure diagnostics**: Preserve safe HTTP status, ngrok/agent error codes, and SDK version in flow logs without response bodies or secrets. Cleanup failures no longer hide the original tunnel rejection. Added offline regression tests using the real SDK request builder.

## [v1.15.4]

### Added
- **Persistent Studio flow logs**: Rotating JSONL files record Kaggle setup/startup, API requests, readiness, job stages, cancellation, per-clip rendering and recoverable fallbacks. Run/request/job IDs, durations, exception locations and numeric exit codes enable tracing without storing credentials, payloads or raw library output. A managed ASGI launcher records API import failures before lifespan starts; notebook instructions explain downloading logs and backups.

### Fixed
- **Kaggle renderer startup**: Select Matplotlib's non-interactive `Agg` backend in the managed subprocess environment. Inherited notebook inline backends can raise `ValueError` when MediaPipe imports Matplotlib in a venv without Jupyter packages. The notebook kernel and CLI environment are unchanged.
- **Readiness diagnostics**: Preserve the failed import module, safe exception categories/traceback locations, nested causes, and renderer dependency versions in startup failures. Raw exception text, source lines, local variables, and filesystem paths remain excluded; an unspecified import failure no longer automatically recommends recreating the environment.

## [v1.15.3]

### Fixed
- **Kaggle startup hooks**: Include `wrapt` in the isolated Kaggle requirements and disable Kaggle's automatic Gemini proxy patch for the managed backend, preserving Studio's configured provider behavior.
- **Notebook Secrets diagnostics**: Stop in Configure API Keys when the ngrok token is unavailable, explain exact-label/notebook-attachment requirements, and report only reader error classes without exposing secret values or provider response bodies.

## [v1.15.2]

### Fixed
- **Kaggle venv bootstrap**: Create isolated environments without invoking distro `ensurepip`. Validate the actual target interpreter, recover missing pip through host pip or the official PyPA bootstrap, and repair a valid partially created venv on rerun without deleting project outputs or installing into the notebook kernel.

## [v1.15.1]

### Fixed
- **Kaggle Studio dependencies and startup**: Run the backend in an isolated environment and a fresh Python process, with compatible NumPy/native-library constraints, checked installation, and renderer readiness checks before publishing the tunnel URL. Setup no longer deletes the notebook working directory or hides installer failures.
- **Web API readiness**: Added `/api/ready` to verify actual native imports and FFmpeg. Job admission fails early when the runtime is broken; `/api/health` remains the liveness endpoint.
- **Worker correctness**: Forward detected YouTube cookies, validate the selected AI provider, honor the Bypass AI toggle, validate job reuse and uploaded paths, and report failed renders accurately. Non-MP4 diarization no longer risks deleting the uploaded source.
- **Job lifecycle**: Cancel requests are cooperative and retained until the worker stops. Job snapshots are written atomically, interrupted jobs become failed after restart, and terminal SSE events include the final job state. API jobs are serialized to avoid collisions in shared renderer temporary files.
- **Web Studio connection and results**: Preserve the last working URL when a connection attempt fails, refresh pages after reconnect, send the ngrok bypass header on SSE requests, and fetch final clip results before stopping progress updates.
- Corrected the current notebook path in both READMEs and added Kaggle setup/troubleshooting documentation and regression tests. Existing CLI arguments and general CLI dependency files are unchanged.

## [v1.15.0] - 2026-09-26

### Added
- **YouTube Cookies Support**: Added `--yt-cookies` flag to solve 403 Forbidden / bot detection errors from YouTube. You can now pass cookies from your browser (e.g. `--yt-cookies chrome`) or point to a exported `cookies.txt` file (e.g. `--yt-cookies /path/to/youtube_cookies.txt`).
- **Jupyter Notebook Auto-Detection**: In Kaggle and Google Colab, `youtube_cookies.txt` is automatically detected and applied without needing to modify commands.
- **Web Studio Auto-Detection**: The backend API will automatically use `youtube_cookies.txt` if it exists in the project root.

---

## [v1.14.0] - 2026-09-25

### Added
- **Batch Multi-URL Processing**: You can now pass multiple URLs to the `--url` argument (e.g. `--url "link1" "link2" "link3"`). 
  - Each video is processed sequentially.
  - Generates a combined `batch_manifest.json` report at the end.
  - Automatically isolates outputs per URL into separate subdirectories (e.g., `outputs/video_1_ID/`) to prevent file collisions.
  - If a video fails, the pipeline automatically skips it and proceeds to the next video instead of crashing completely.
- **Whisper Pre-loading**: In batch mode, the heavy `faster-whisper` model is loaded only once and reused across all videos to drastically reduce subsequent initialization times.
- **Auto-Cleanup**: Added `--cleanup-source` flag to automatically delete the downloaded source video and subtitles immediately after a render finishes, saving significant disk space during large batch runs.

---

## [v1.13.4] - 2026-08-01

### Added
- **Web Studio Backend Shutdown**: Added a dedicated `POST /api/shutdown` endpoint to gracefully terminate the Uvicorn server in Kaggle/Colab environments.
- **Stop Server UI**: Added a "Stop Server" button directly into the main Studio sidebar (visible when connected) and the Connect Modal, allowing users to safely shut down the remote Kaggle notebook instance directly from the static frontend.

---

## [v1.13.3] - 2026-08-01

### Fixed
- **Web Studio Ngrok Block**: Added the `ngrok-skip-browser-warning: true` header to all `fetch` requests in `docs/studio/api.js` to automatically bypass the ngrok free-tier warning page that previously broke the API client.
- **Kaggle Server Event Loop Crash**: Modified `notebooks/Kaggle_Studio_Server.ipynb` to launch Uvicorn safely within Jupyter's existing asyncio event loop using `await server.serve()`, and removed the background threading and redundant status checks. The server now runs in the foreground reliably without throwing `RuntimeError`.

---

## [v1.13.2] - 2026-08-01

### Fixed
- **Web API BGM Import Error**: Fixed a breaking `ImportError` in `web/api/config_adapter.py` that caused the FastAPI server to fail on startup. Synchronized the API imports with the latest BGM refactoring in `clipping/config.py` (replaced `BGM_POOL` with `BGM_MODE`, `BGM_MOODS`, and `BGM_DIR`).

---

## [v1.13.1] - 2026-08-01

### Fixed
- **Web API Path Resolution**: Fixed a path resolution bug in the FastAPI backend (`os.getcwd()`) that caused 404 errors when downloading or previewing clips. The backend now reliably calculates absolute paths (`OUTPUTS_DIR`, `UPLOAD_DIR`, and `PERSIST_PATH`) relative to the project root, ensuring file serving works perfectly regardless of the working directory the server was launched from.

---

## [v1.13.0] - 2026-08-01

### Added
- **Web Studio (GitHub Pages + Remote GPU)**: A full browser-based Clipping Studio dashboard hosted on GitHub Pages that connects to a Kaggle/Colab notebook backend via ngrok tunnel.
  - **Dashboard** (`pages/studio/index.html`): Real-time job overview with stats cards (total jobs, completed, total clips, system status), job list with status badges, and auto-polling.
  - **New Job** (`pages/studio/new-job.html`): Full job creation form with URL/Reuse mode toggle, platform selector, clip count, aspect ratio, font style, AI provider, Whisper model, device selection, and 9 feature toggles (B-Roll, Hook Glitch, BGM, Karaoke, Hook V2, Silence Trim, YouTube Subs, No Subs, Bypass AI).
  - **Job Detail** (`pages/studio/job.html`): Real-time progress tracking via SSE + polling fallback, step indicators (Download → Transcribe → AI Analysis → Metadata → Render → Done), clip results with video preview and download links, and activity log viewer.
  - **Settings** (`pages/studio/settings.html`): API key management (Google Gemini, Pexels, HuggingFace, NVIDIA) with show/hide toggle, system info display (GPU, Whisper model, AI provider), and connection management.
  - **Connect Modal**: Paste tunnel URL, test connection with health check, auto-save to localStorage.
  - **Shared API Client** (`pages/studio/api.js`): IIFE module handling all backend communication — no build tools required.
  - **Kaggle Notebook** (`notebooks/Kaggle_Studio_Server.ipynb`): Ready-to-run notebook that starts the FastAPI backend and creates an ngrok tunnel. Compatible with both Kaggle Secrets and Colab userdata.
  - **Design**: Pure HTML/CSS/JS with Tailwind CDN, Inter/Outfit fonts, Lucide icons, glassmorphism cards, light/dark mode toggle, responsive sidebar layout, and smooth micro-animations.
  - Added `https://naufalrizqullah.github.io` to CORS origins in `web/api/app.py`.
  - Added "🎬 Clipping Studio" navigation link and "Open Studio" button to landing page (`pages/index.html`).

---

## [v1.12.0] - 2026-08-01

### Added
- **Image Watermark Support**: The watermark engine now fully supports image-based watermarks in addition to text watermarks.
  - Supported formats: **PNG** (with alpha transparency), **JPG**, **JPEG**, **WEBP**, **BMP**, **TIFF**.
  - Auto-scaling via `--watermark-scale` (default: 15% of frame height) with aspect ratio preservation.
  - Transparent PNG files render with proper alpha blending — ideal for logos and branding.
  - Non-alpha images (JPG) are automatically converted to RGBA for consistent compositing.
  - Image is loaded and converted once, then cached per frame-size for optimal per-frame performance.
  - File format validation at CLI parse time with clear error messages.
  - Usage: `--watermark --image "logo.png" --position top-right --padding 20 --opacity 50 --watermark-scale 10`

---

## [v1.11.0] - 2026-07-31

### Added
- **Watermark Feature**: Added support for customizable text watermarks overlaid on all rendered clips across all modes (Hybrid, Split-Screen, Camera-Switch).
  - Configurable text via `--text "Your Watermark"`.
  - Configurable position (`--position`) with 9 standard alignments (e.g., `center-right`, `top-left`).
  - Configurable padding from edges (`--padding`) and opacity (`--opacity`).
  - Auto-scaling font size with manual override via `--watermark-font-size`.
  - Built with a modular engine `clipping/studio/watermark.py` to support future image watermark capabilities.

---

## [v1.10.4] - 2026-07-20

### Added
- **YouTube Tracker: Random Unused Video**: Added a "Random Picker" feature in the YouTube Tracker to randomly select 1 unused video (prioritizing newer ones) from all playlists or manually added videos. Includes a new `#/random` route, detail view with sources, and a quick "Mark as Used" button.

---

## [v1.10.3] - 2026-07-18

### Fixed
- **Edge Glow Loop Stutter**: Fixed visual stutter/flash at 10-second loop points. The generator now mathematically adjusts the rotation speed so that color rotation aligns perfectly at the boundary.

### Added
- **Edge Glow Mode (`--edge-glow-mode`)**: Added a new CLI option with choices `['default', 'smooth', 'full']`. Defaults to `smooth` for automatic seamless loop rendering. Set to `full` to render glow across the full duration of a video without looping, or `default` to keep the original behavior.

---

## [v1.10.2] - 2026-07-16

### Improved
- **Unified Reel Status Polling**: Simplified `poll_reel_status` by removing the `wait_for` parameter. Both `PUBLISHED` and `SCHEDULED` reels now wait for `publishing_phase.status == "complete"` — Meta confirms this phase completes for both modes. The `publish_status` field (`"published"` or `"scheduled"`) from `publishing_phase` now determines the final manifest status, aligning with the official [Meta Video API Reels Publishing docs](https://developers.facebook.com/docs/video-api/guides/reels-publishing).
- **Post ID Storage**: `post_id` returned by `finish_reel` is now stored in manifest (`fb_post_id`) and upload results for referencing the actual Facebook Page post.
- **API Compatibility**: Status checks now accept both `"complete"` and `"completed"` phase statuses (Meta docs say `"completed"`, actual API returns `"complete"`).
- **Enhanced Status Sync**: `refresh_existing_facebook_statuses` now uses `publishing_phase.publish_status` for accurate status determination, and adds `"uploaded"` to the set of syncable statuses for timeout recovery.
- **Richer Polling Logs**: Status polling now logs `publish_status` alongside phase statuses for better debugging.

### Added
- **Rate Limit Enforcement (30 Reels / 24h)**: Counts recent uploads from the manifest (`fb_uploaded_at_utc` within the last 24 hours) before starting a batch. If the 30-Reel rolling window limit is reached, the batch is blocked. If only partial quota remains, the batch is automatically trimmed to the remaining slots.
- **Schedule Time Validation**: Validates `scheduled_publish_time` against Meta's platform limits before calling the API:
  - **Minimum 10 minutes**: If the calculated schedule is less than 10 minutes from now, it is automatically bumped to `now + 10 minutes` with a warning.
  - **Maximum 29 days**: If the calculated schedule exceeds 29 days from now, the batch is stopped (no further clips are uploaded).

---

## [v1.10.1] - 2026-07-15

### Fixed
- **Meta Reels API Timing / Sequence Timeout & Polling Logic**: Overhauled the Reels upload and status checking flow:
  - **Differentiated Polling**: Swapped sequence to call `finish_reel` before checking status. `PUBLISHED` reels now poll until `publishing_phase == "complete"`, while `SCHEDULED` reels only poll until `processing_phase == "complete"` (since scheduled reels remain pending-publication until their schedule time).
  - **Comprehensive 3-Phase Status Checks**: `poll_reel_status` now tracks and checks status for `uploading_phase`, `processing_phase`, and `publishing_phase`, raising a detailed exception on any error state.
  - **Status Synchronization**: Added `refresh_existing_facebook_statuses()` to check the Graph API for `pending`, `scheduled_processing`, and `scheduled` Reels on startup and update them. Includes transitioning `scheduled` to `published` once live.
  - **Status Check Timestamp**: Added `fb_status_checked_at_utc` field to preserve the original upload timestamp `fb_uploaded_at_utc` when running status synchronization checks.
  - **Manifest Persistence**: Added automatic fallback to load `updated_manifest_file` (e.g. `render_manifest_fb_uploaded.json`) if it exists, preserving upload states across multiple uploader executions.
  - **Anti-Duplication Skip Check**: Changed candidate selection to skip any item that has an existing `fb_video_id` regardless of status.
  - **Explicit Page ID & Validation Match**: Exchanged implicit `/me/video_reels` endpoints with explicit `/{page_id}/video_reels` and verified that the validated access token matches the configured `META_PAGE_ID`.
  - **Exception Tracking**: Initialized `video_id = None` before the upload session to ensure partially-created Reel session IDs are persisted in the manifest on failure.

---

## [v1.10.0] - 2026-07-14

### Added
- **Facebook Pages Reels Auto-Uploader (`facebook_uploader`)**: New standalone module for uploading Reels to Facebook Pages via the Meta Graph API. Follows the same manifest-based architecture as the YouTube uploader.
  - **4-Step Reel Upload Flow**: Create session → upload binary → poll processing status → finish (publish or schedule).
  - **Smart Scheduling with Cursor**: Reads existing scheduled posts from Facebook (`/{PAGE_ID}/scheduled_posts`), maintains a `last_assigned_time` cursor during the batch, and schedules subsequent clips at configurable intervals (default: 5 hours).
  - **Publish or Schedule**: First clip is published immediately if no existing queue; subsequent clips are scheduled via `video_state=SCHEDULED` with `scheduled_publish_time`.
  - **Fail-Fast Safety**: If any upload step fails or `SCHEDULED` is rejected by the API, the batch stops immediately — no fallback to `PUBLISHED` (prevents accidental mass-publish).
  - **Incremental Save**: Upload results and updated manifest are saved after each clip, so progress is never lost.
- **Facebook Uploader CLI (`scripts/run_fb_upload.py`)**: New CLI entry point mirroring `scripts/run_upload.py` for YouTube.
  - `--manifest-file`: Input manifest from clipping pipeline (default: `outputs/render_manifest.json`).
  - `--result-file`: Output upload trace JSON (default: `outputs/fb_upload_results.json`).
  - `--interval-hours`: Gap between scheduled videos (default: `5`).
  - `--test-mode`: Upload only the first video for testing.
  - `--tz-name`: Timezone for scheduling (default: `Asia/Makassar`).

### New Modules
- **`facebook_uploader/__init__.py`**: Package init, exports `upload_manifest_to_facebook`.
- **`facebook_uploader/uploader.py`**: Core upload logic — config/auth, scheduling, 4-step Meta Graph API flow, and main pipeline orchestrator.

---

## [v1.9.1] - 2026-07-09

### Added
- **Anti-Sliding Speaker Snap**: Implemented a caching mechanism for the last-known crop coordinates (`cx`, `cy`, `zoom`) per speaker in `--camera-switch` and `--dynamic-split` (`full` layout) modes. When switching back to a known speaker, the camera instantly snaps to their last location instead of awkwardly sliding across the 16:9 frame.
- **Switch Blend Duration (`--switch-blend-duration`)**: Added an option to customize the transition behavior when switching speakers. 
  - `0.0` (default) performs an instant snap (zero sliding).
  - `> 0` (e.g. `0.2`) performs a smooth, quick blend from the last-known position to the current smoothed position over the specified seconds.

---

## [v1.9.0] - 2026-07-09

### Added
- **B-Roll in Split-Screen & Camera-Switch**: B-Roll footage (Pexels) is now composited in `--split-screen` and `--camera-switch` modes, matching the existing behavior of the standard hybrid renderer. Previously, B-Roll data was only utilised in hybrid mode.
- **Voiceover Length Control (`--voiceover-length`)**: New CLI flag to control AI-generated commentary script duration. Options: `short` (~5-15s, 1-2 sentences), `normal` (~20-40s, 3-5 sentences), `long` (~40-60s, 5-7 sentences). Default changed to `short` so voice-over intros are brief by default.
- **Ambient Edge Glow on Voice-Over Intro**: The freeze-frame voice-over intro segment now features a slow-moving, multi-hue gradient glow around all four edges (Gemini-style ambient lighting). Generated via the new `clipping/studio/edge_glow.py` module and composited using FFmpeg `blend=screen`.
- **Full-Clip Edge Glow (`--edge-glow`)**: New CLI flag to apply the ambient edge glow effect across the **entire** output video (hook, voice-over, B-roll, and main clip). Without this flag, glow only appears on the voice-over intro segment. Implemented as a post-processing pass after final concat.

### Changed
- **Relaxed Spectrum Visualizer**: The voice-over intro waveform animation is now calmer — added a `lowpass=f=400` audio filter (removes high-frequency jitter) and reduced the render rate from `30` to `20` fps for smoother, less "noisy" wave movement.

### New Modules
- **`clipping/studio/edge_glow.py`**: Self-contained generator that produces a looping edge-glow overlay video using vectorised NumPy/OpenCV operations and piped FFmpeg encoding.

---

## [v1.8.1] - 2026-06-29

### Fixed
- **AV1 Codec Filter Bug**: Fixed an issue where `yt-dlp` would download AV1 videos (which crash Colab T4 hardware decoding) when `--source-height 1080` or `max` was used. AV1 is now strictly excluded even if packaged inside an `.mp4` container.
- **Voice-Over `use-dlp-subs` Crash**: Fixed a `KeyError: 'text'` crash that prevented voice-over generation when using the `--use-dlp-subs` flag, by safely supporting the YouTube JSON3 segment format.

## [v1.8.0] - 2026-06-29

### Added
- **AI Voice-Over Commentary Pipeline**: Added `--voiceover` flag to transform auto-clips into original commentary/reaction videos to prevent copyright/reused content bans.
  - Generates sharp analysis/opinion scripts (3-5 sentences) using Gemini AI.
  - Synthesizes natural-sounding narration using `edge-tts` (free, no GPU required).
  - Automatically ducks original video audio (to 15%) and overlays the AI narration as the dominant track.
  - Overrides the burned-in video subtitles to display the AI's commentary text instead of the original transcript.
- **Voice-Over Config Options**: Added `--voiceover-voice` (default: `en-US-AvaNeural`), `--voiceover-lang` (default: `en`), `--voiceover-style` (analysis, reaction, lesson, summary), `--voiceover-volume`, and `--original-volume`.

## [v1.7.6] - 2026-06-26

### Added
- **Wiki Documentation**: Created a comprehensive GitHub Wiki with 15 pages covering Getting Started, CLI Reference, Feature Guides, Colab deployment, and a detailed YouTube API Setup Guide.

## [v1.7.5] - 2026-06-26

### Added
- **URL Checker**: Added a new sidebar menu item "URL Checker" under Views. Users can paste a YouTube URL to quickly check if the video is already in the local tracker, view its status, and see which playlists it belongs to, without accidentally adding it to the database.

### Fixed
- **UI & Modal Layout Bug**: Fixed a frontend layout issue where the URL Checker results were overlapping, and fixed a broken "Edit Video Status" modal caused by rogue whitespace in HTML string templates and API fetch URLs.

## [v1.7.4] - 2026-06-23

### Fixed
- **Zombie Process Bug**: Fixed an issue where the background `yt_dlp` fetching threads failed to terminate when shutting down the server with `Ctrl+C`, resulting in zombie processes that caused the browser UI polling to hang indefinitely.
- **Missing Progress Bar**: Fixed a UI bug where the background fetching progress bar failed to render on the Playlist detail view page.

### Changed
- **Stuck Pulls Optimization**: Added a startup optimization to automatically reset any interrupted or stuck "running" background pulls in the database to a "failed" state, preventing perpetual loading states in the frontend after a server crash or abrupt restart.

## [v1.7.3] - 2026-06-24

### Added
- **Reschedule YouTube**: Added a new CLI tool `youtube_uploader/reschedule_youtube.py` to reschedule YouTube videos that are still scheduled or private.
- **Reschedule YouTube**: Updated `youtube_uploader/reschedule_youtube.py` to use the new `YouTubeUploader` class and added proper error handling for API quota and rate limits.
- **Reschedule YouTube**: Updated `youtube_uploader/reschedule_youtube.py` to support rescheduling videos with `part="status"` by including all necessary fields in the update request.

## [v1.7.2] - 2026-06-23

### Added
- **Asynchronous Fetching**: Fetching playlists is now done asynchronously in the background. The user interface remains responsive and displays a real-time progress bar to track the fetching process.
- **Channel Avatars**: YouTube channel profile pictures are automatically fetched in the background and rendered natively in the UI.

## [v1.7.1] - 2026-06-23

### Added
- **Dedicated Navigation**: Added standalone pages for Playlists (`#/playlists`) and Manual Videos (`#/manual`) with static sidebar links for direct access, decluttering the dashboard view.
- **Duplicate Prevention**: Added validation when adding manual videos. If a video is already in the database, a warning popup is shown and no data is modified.

## [v1.7.0] - 2026-06-23

### Added (YouTube Tracker)
- **Bulk Status Updates**: Added "Select All" and checkbox selection for videos in Duplicates, Source Detail, Channel Detail, and Search pages to mark multiple videos as Used, Candidate, Unused, or Skipped at once.
- **Quick Actions**: Added a quick "✓ Used" button on video rows to mark them instantly without opening the edit modal.
- **Improved Dashboard UI**: Split the "Add Playlist" and "Add Manual Video" forms into always-visible side-by-side cards.
- **Large Playlist Support**: Fixed an issue where playlists with >100 videos were being truncated. Added robust 3x retry logic with exponential backoff for fetching metadata.
- **Channel Avatars**: YouTube channel profile pictures now display on the Channels grid and inside the Channel Detail page headers.


---

## [v1.6.4] - 2026-06-22

### Changed
- **Split Mode Subtitles**: Updated subtitle rendering logic to automatically center text vertically when using the `split` ratio. Standard margin and alignment configurations are perfectly preserved and restored for other aspect ratios like `9:16` and `16:9`.

---

## [v1.6.3] - 2026-06-19

### Fixed
- **FFmpeg Crash in BGM Ducking**: Fixed a critical filtergraph crash during the BGM rendering phase (mode `ducking`). Previously, the vocal audio stream was improperly connected to two different filters (`sidechaincompress` and `amix`) simultaneously without using `asplit`, causing immediate FFmpeg failure. Also removed deprecated parameters (`dropout_transition`) from `amix` to ensure compatibility across all newer FFmpeg versions (v6.0+).

---

## [v1.6.2] - 2026-06-19

### Added
- **BGM Mixing Mode (`--bgm-mode`)**: New CLI flag to choose between two BGM mixing strategies:
  - `ducking` *(default)*: Sidechain compress — BGM volume automatically lowers when speech is detected, then returns to normal during silence.
  - `background`: Constant low-volume mix — BGM plays at a steady volume throughout the clip without any dynamic adjustment.
- **Centralized Filter Builder**: Extracted all FFmpeg audio filter logic into `build_bgm_filter()` in `audio_bgm.py`, eliminating duplicated filter strings across `core.py`.

### Changed
- **`audio_bgm.py` Cleanup**: Removed ~20 unused imports (`cv2`, `mediapipe`, `numpy`, `requests`, `PIL`, `yt_dlp`, etc.) that were leftover from the original Pixabay scraping code. The module now only imports `os` and `random`.

---

## [v1.6.1] - 2026-06-19

### Changed
- **Local BGM Asset Pool**: Refactored the Auto-BGM & Ducking feature to read MP3 files from a local directory (`assets/bgm/`) instead of relying on fragile web scraping from Pixabay. This resolves stability issues, rate-limiting, and failed downloads during the rendering pipeline. The system now randomly selects an MP3 based on the AI's requested mood (e.g., `chill`, `epic`, `sad`). It will automatically fallback to rendering without BGM if the local asset pool is empty.

---

## [v1.6.0] - 2026-05-22

### Added
- **Web GUI Studio**: Built a complete, responsive React/Vite dashboard to replace the CLI-only workflow. Features real-time job monitoring, rich configuration forms, visual progress tracking, and an integrated media gallery for downloading clips.
- **FastAPI Backend**: Built a robust, asynchronous REST API (`web/api/app.py`) with an in-memory job queue and persistent JSON storage (`outputs/jobs.json`) to handle concurrent clip generation without blocking.
- **Real-Time Progress Streaming**: Integrated Server-Sent Events (SSE) to stream live pipeline logs and progress percentages directly to the browser dashboard.
- **Docker Deployment**: Fully containerized the application with a multi-stage `Dockerfile` and `docker-compose.yml`, enabling one-click deployment of the entire backend, frontend, and rendering stack in an isolated environment.
- **API Key Management UI**: Added a settings page to configure Gemini, Pexels, HuggingFace, and NVIDIA API keys dynamically without manually editing `.env` files.

---

## [v1.5.4] - 2026-05-22

### Changed
- **Hook V2 Trailing Flash**: Added a flash/glitch transition after the **last** hook item, right before the main clip starts. Previously transitions only appeared between items — now the intro ends with a clean flash that separates the hook from the main content.

---

## [v1.5.3] - 2026-05-21

### Changed
- **Hook V2 Text Overlay Removed**: Removed the `drawtext` text overlay from Hook V2 micro-hook clips. The intro clips now render as clean video-only with face-tracking crop and no burned-in text.

---

## [v1.5.2] - 2026-05-20

### Fixed
- **Hook V2 Independent of `--no-hook`**: Fixed a critical issue where `--no-hook` was also disabling Hook V2. Now `--no-hook` only disables the old V1 teaser hook (3-second glitch intro), while `--hook-v2` works independently regardless of the `--no-hook` flag.
- **Hook V2 Missing from Final Output**: Fixed the final concat step which was discarding the rendered Hook V2 `.ts` file when `--no-hook` was active. The concat logic now has three distinct paths: Hook V2 (direct concat, no v1 glitch needed), Hook V1 (with glitch transition), and no hook.

---

## [v1.5.1] - 2026-05-20

### Fixed
- **Hook V2 Propagation Bug**: Fixed an issue where the multi-hook intro was only being rendered for the first clip (Rank 1). The pipeline now correctly applies the hook to all clips when the `--hook-v2` flag is provided, and auto-generates fallback hooks using timing division if the AI fails to return the `items` array.
- **Hook V2 Transition Rendering**: Fixed a silent FFmpeg failure when concatenating hook clips with transitions. MP4 transition files generated by `v2_helpers` are now correctly converted to `.ts` using `-c copy -bsf:v h264_mp4toannexb` to prevent hardware encoder crashes during stream remuxing.

---

## [v1.5.0] - 2026-05-20

### Added
- **Multi-Hook Intro V2 (`--hook-v2`)**: New dynamic multi-clip intro generator. AI picks 3-4 of the most punchy/controversial micro-moments from the clip, renders them as rapid-fire 0.5-2 second hooks, and stitches them together with customizable flash or glitch transitions. Configurable via `--hook-v2-items`, `--hook-v2-style`, and `--white-flash-duration`.
- **Segment-Based Clip Trimming**: AI now analyzes each clip for boring, silent, or filler sections and returns `keep_segments` — only the best parts are rendered and concatenated. This dramatically improves pacing, especially for long-form clips with dead air.
  - BGM ducking is applied after segment concatenation to ensure seamless audio across cuts.
  - Disable with `--no-segment-trim` to render full start-to-end as before.
  - Use `--silence-trim` to instruct AI to aggressively remove all pauses >0.5s.
- **V2 Transition Helpers**: New `clipping/studio/v2_helpers.py` module that generates white-flash and RGB-glitch transition clips using FFmpeg `lavfi` filters.
- **New CLI Flags**: `--hook-v2`, `--hook-v2-items`, `--hook-v2-style`, `--white-flash-duration`, `--no-segment-trim`, `--silence-trim`.

---

## [v1.4.0] - 2026-05-11

### Added
- ~~**Story Clip Mode (`--story-mode`)**: Removed in a later version.~~
- **New CLI Flags**:

### Changed
- **`--url` is now required**: The `--url` flag is required for all modes.

---

## [v1.3.0] - 2026-05-09

### Added
- **Multi-Platform Source Support**: Refactored the source engine to support multiple video platforms natively via the new `--source` CLI flag. You can now download videos directly from `youtube` (default), `tiktok`, `instagram`, and `gdrive`.
  - When a non-YouTube platform is selected, the download engine uses a simplified `yt-dlp` format selector optimized for their single-quality serving.
  - YouTube subtitle fallback (`--use-dlp-subs`) is automatically skipped for non-YouTube sources — Whisper is always used for transcription.
- **Source Platform Banner**: The startup banner now displays the active source platform for clarity.

### Fixed
- **HEVC PyAV Crash (TikTok)**: Fixed an `IndexError: tuple index out of range` crash during Whisper transcription. `yt-dlp` was occasionally fetching TikTok videos encoded in highly compressed H.265 (`bytevc1`), which caused PyAV's container demuxer to fail in environments like Kaggle and Colab. The non-YouTube download selector has been explicitly tuned (`bestvideo[vcodec^=h264]`) to prefer H.264 codecs, ensuring flawless audio extraction and maximum compatibility.
- **Google Drive Download (429 Rate-Limit)**: Replaced `yt-dlp`'s unreliable Google Drive extractor with a dedicated `gdown`-based downloader. `gdown` handles Google Drive authentication and cookie management far more reliably, resolving `HTTP Error 429: Too Many Requests` failures in Kaggle/Colab environments.
- **Post-Download Verification**: Added file existence checks after every download. If the video file is not found (e.g. due to rate-limiting, invalid URLs, or network issues), the pipeline now raises a clear error immediately instead of proceeding to Whisper transcription on a missing file.
- **Backward Compatibility**: Restored `--tiktok` as a deprecated CLI flag alias that maps directly to `--source tiktok` to prevent existing automated scripts and Colab notebooks from breaking.

---

## [v1.2.3] - 2026-05-08

### Fixed
- **Dynamic Aspect Ratio for Split-Screen & Camera Switch**: Fixed a bug where both Split-Screen (`MODE_SPLIT=True`) and Camera Switch rendering engines would statically force a `9:16` output regardless of the user's `--ratio` configuration. These modes now correctly support dynamic canvas bounds and arithmetic for arbitrary aspect ratios (such as `1:1`, `3:4`, and `4:5`) as intended.

---

## [v1.2.2] - 2026-05-07

### Added
- **Static Center Crop**: Added `--static-crop` flag to disable face tracking for `1:1`, `3:4`, and `4:5` output ratios. When active, the system bypasses AI detection and performs a direct, static center-crop, dramatically speeding up the rendering pipeline for formats that don't strictly require face-tracking.

---

## [v1.2.1] - 2026-05-06

### Added
- **Viral-Bility Scoring**: Added `viral_score` (1-100) to the AI analysis engine. The system now evaluates each clip's viral potential based on hook strength, emotional impact, and retention markers.
- **Viral-First Ranking**: Updated the pipeline to automatically sort generated clips by their `viral_score` in descending order, sequentially re-assigning ranks 1-N based on viral potential.
- **Integrated Account Classification**: Added a specialized classification layer to the metadata prompt. AI now automatically assigns each clip to a target account (Business, Life, Creator, or Muslim) based on its specific "angle" and content niche.
- **Modular Account Config**: Extracted target account definitions into a centralized `TARGET_ACCOUNTS` variable in `engine.py`. This allows for easy customization of account names, bios, and classification rules without modifying the core prompt text.
- **Visual B-Roll Hook Recommendations**: Added `recommended_visual_broll_hook` to AI-generated clip metadata. It provides 2-5 opening visual hook ideas (0-3 seconds) with search keywords and rationale, acting as a creative reference for manual B-roll hunting.
- **Enhanced Metadata Preview**: Expanded the CLI metadata preview to display the new `viral_score`, Target Account destination, and the AI's classification rationale.

---

## [v1.2.0] - 2026-05-01

### Added
- **Multi-Ratio Output Support**: Added three new output aspect ratios — `1:1` (Square), `3:4` (Instagram Portrait), and `4:5` (Facebook/Instagram Feed). All three use the same face-tracking crop behavior as `9:16`, automatically detecting and following faces within the narrower frame.
  - CLI usage: `--ratio 1:1`, `--ratio 3:4`, `--ratio 4:5`
  - Split-screen, camera-switch, B-roll, subtitles, glitch transitions, and dev-mode all fully support the new ratios.

### Fixed
- **16:9 Letterbox (No Stretch)**: When the source video's aspect ratio doesn't match the 16:9 output (e.g., a 9:16 or 1:1 source rendered to 16:9), the system now applies proper **letterboxing** (black bars) to preserve the original proportions instead of stretching the image to fill the frame.

---

## [v1.1.2] - 2026-05-01

### Fixed
- **Glitch Effect NameError**: Fixed a `NameError: name '_get_render_dims' is not defined` in `clipping/studio/effects.py`. Restored the missing import that was lost during the code extraction phase of the studio modularization.

---

## [v1.1.1] - 2026-05-01

### Fixed
- **Studio Orchestrator NameError**: Fixed a `NameError: name '_load_studio_internal_module' is not defined` in `clipping/studio/core.py`. Added the missing internal module loader definition to ensure the main orchestrator can correctly resolve and load specialized sub-modules at runtime.

---

## [v1.1.0] - 2026-05-01

### Changed
- **Core Engine Modularization**: Completed the second phase of the Studio architecture refactoring. The massive 3700-line `clipping/studio/core.py` file has been cleanly split into 11 specialized sub-modules (e.g., `face_detection.py`, `typography.py`, `render_hybrid.py`, `subtitles.py`).
- **Preserved Public API**: `core.py` was converted into a pure orchestrator that dynamically imports these sub-modules. The execution flow, business logic, FFMPEG operations, and public interfaces remain 100% untouched to guarantee perfect backward compatibility.
- **Enhanced Code Documentation**: Added comprehensive docstrings to all major functions across the newly created internal modules, detailing their arguments, return values, and side effects.

---

## [v1.0.7] - 2026-04-28
### Fixed
- **Dynamic Split Dev Visibility**: Fixed the developer UI in `--split-screen` with `--dynamic-split` enabled. Previously, the inactive "ghost" horizontal Split-screen boundary lines were permanently drawn over the feed even when the system dynamically transitioned into a full single-speaker 9:16 layout. The rendering logic now exclusively toggles and draws only the layout boundaries that are currently active, ensuring a perfectly clean display.

---

## [v1.0.6] - 2026-04-28

### Fixed
- **Standard Mode Output Logger Crash**: Fixed a critical bug in standard Hybrid layout where rendering aborted halfway via an `UnboundLocalError`. The progress logger attempted to use the `format_seconds` time helper, which was accidentally isolated only within the `--dev-mode` scope during recent refactoring. The helper has been globally elevated safely.

---

## [v1.0.5] - 2026-04-28

### Fixed
- **UnboundLocalError Crash**: Fixed a crash inside the newly upgraded Hybrid `dev-mode` (`cannot access local variable 'math' where it is not associated with a value`) caused by an improper inline `import` scope. This logic has been rewritten to native python integers.

---

## [v1.0.4] - 2026-04-28

### Added
- **Hybrid Merge Output Dev UI**: The basic Hybrid 9:16 layout now fully supports the sophisticated side-by-side `--dev-mode-with-output-merge` developer user interface. It draws the `DIRECTOR'S CONSOLE (Raw 16:9)` alongside the `FINAL OUTPUT (Crop 9:16)` with the dynamic neon green HUD text (tracking layout status and timestamps), achieving full visual parity with the podcast Split-Screen debugging view!

---

## [v1.0.3] - 2026-04-28

### Fixed
- **Dev-Mode Hybrid Visuals Crash**: Fixed another leftover reference bug (`name 'get_box' is not defined`) in standard 9:16 mode rendering when Developer Visualization mode (`--dev-mode`) is enabled. Added the missing box-retrieval function to the hybrid engine.
- **Dev-Mode Aim Lines Geometry**: Fixed a visual bug in standard Hybrid Dev Mode where the yellow tracking crosshairs ("aim lines") extending from the face bounding box scaled incorrectly, causing them to shoot past the right boundary and invert inwardly on the left boundary. They now perfectly anchor themselves strictly from the face's bounding box edges to the outer edges of the 9:16 focus window.

---

## [v1.0.2] - 2026-04-27

### Fixed
- **Standard Layout Crash**: Fixed a `NameError: name 'default_x' is not defined` crash that affected the basic Hybrid 9:16 layout rendering (`--no-split-screen`). This was an obsolete variable left over from the coordinate mapping refactor. Standard mode rendering is now fully operational again.

---

## [v1.0.1] - 2026-04-27

### Added
- **Standard Layout Parity**: The standard 9:16 render mode (used when Split-Screen is disabled) has been internally updated to use the exact same responsive `camera snap threshold` and `median startup logic` as the advanced Split-Screen tracking engine. This guarantees perfectly centered teleportation across scene-cuts regardless of rendering mode.

---

## [v1.0.0] - 2026-04-27

### Added
- **🎉 MAJOR STABLE RELEASE**: The 1.0.0 release graduates the `opensource-clipping` pipeline into a fully production-ready state! It finalizes all major milestone features including the multi-provider AI backend, High-Resolution renders, and the highly robust Dynamic Split-Screen / Camera-Tracking engines.

---

## [v0.9.18] - 2026-04-27

### Fixed
- **Phantom Interpolation Gap**: Resolved a major camera tracking bug in Visual-Only mode (`--split-trigger face`) where tight-shots (1 face) were randomly assigned to a single logical speaker stream, causing the fallback layout camera to perceive a "tracking gap". It now perfectly replicates single tight-shot coordinates to both logical tracking streams, completely eliminating the "panning early prior to a scene cut" visual glitch in Full Layout mode.

---

## [v0.9.17] - 2026-04-27

### Added
- **Zero-Delay Scene Cut Detection**: Overhauled the `split→full` and `full→split` layout transition logic in Visual-Only mode (`--split-trigger face`). Transitions now instantly trigger on camera cuts (0 seconds delay), eliminating ghosting and layout lag.
- **Dynamic Tracking Deadzone**: Re-engineered the camera deadzone scale to strictly follow the 9:16 vertical crop width, adapting dynamically to the split zoom level. This dramatically increases tracking responsiveness and prevents faces from remaining stuck near the frame edges in both Full and Split modes.

---

## [v0.9.16] - 2026-04-26

### Added
- **Instant Smart Framing**: Refined the initial state for split-screen and camera-switch modes. Camera zoom now snaps to the optimal separation level on the first frame, eliminating the gradual "zoom-in" effect at the start of clips.
- **Aggressive Face Separation**: Increased the auto-zoom safety margin and added a head-width buffer. This ensures neighboring faces are completely cropped out of frame for a professional, distraction-free view.
- **Dynamic Glitch Scaling**: Transition videos (glitch) now dynamically scale to match the specific resolution of each output stream (Standard, Dev Mode, or Merged Dashboard).
- **Solo Vertical Tracking**: Standardized `buat_video_hybrid` to support full center-point tracking and vertical centering, matching the quality of the podcast pipelines.

### Changed
- **Unified Tracking API**: Standardized internal helper functions to return absolute center coordinates. This simplifies and stabilizes coordinate math for subtitle generation and AI visualization.

### Fixed
- **NameError 'ref_crop_w'**: Resolved a critical runtime error in the smoothing logic where a variable reference was missing.

---

## [v0.9.15] - 2026-04-26

### Added
- **Smart Separation Auto-Zoom**: Implemented dynamic zoom for split-screen and camera-switch modes. The system now adjusts individual panel zoom levels based on neighboring face proximity to ensure the main subject remains isolated and centered, even in crowded podcast shots.
- **Dynamic Vertical Tracking**: Added vertical alignment support across all podcast rendering pipelines. The camera now tracks both X and Y coordinates with configurable biasing via `--split-v-align`.
- **Exposed Split Controls**: Added manual controls for split-screen optimization including `--split-zoom`, `--split-v-align`, `--split-auto-zoom`, and `--split-max-zoom`.

### Fixed
- **Standardized Face Tracking Data**: Overhauled the internal tracking dictionary structure to use absolute center coordinates (`cx`, `cy`) and distance metrics (`dist`) consistently. This definitively resolves the `KeyError` bugs encountered during rapid layout transitions.
- **Robust Auto-Zoom Smoothing**: Integrated independent zoom smoothing for each panel, preventing "vignetting" or sudden jumps in framing during chaotic multi-person scenes.

---

## [v0.9.6] - 2026-04-22

### Fixed
- **Instant Split→Full Transition**: Eliminated the visible "ghost frame" where the split-screen layout persisted for a fraction of a second showing only 1 person in a 2-panel view before switching to full 9:16 crop. The `split→full` transition now fires on the same frame the face count drops to 1, bypassing both the majority-vote window and `MIN_HOLD` timer. The reverse direction (`full→split`) remains guarded to prevent flicker.

---

## [v0.9.8] - 2026-04-25

### Added
- **Configurable Source Download Quality**: Added `--source-height` CLI flag to control preferred source resolution at download time (e.g. `1080`, `1440`, `2160`).

### Changed
- **Default Source Strategy**: If `--source-height` is not provided, downloader now prefers the highest available source quality (`max`) to preserve sharpness after 16:9 → 9:16 crop.

---

## [v0.9.13] - 2026-04-26

### Added
- **Multi-Cloud AI Providers**: Integrated NVIDIA NIM API support (DeepSeek-V3/V4, Llama-3, etc) as an alternative to Gemini.
- **Guided JSON Generation**: Implemented strict JSON schema enforcement for NVIDIA models to guarantee 100% output accuracy.
- **AI-Agnostic Metadata Validator**: Added intelligent field aliasing (e.g., mapping 'peringkat' to 'rank') and auto-flattening for cross-model stability.
- **Failover Logic**: Automated failover from NVIDIA to Gemini if the provider is unavailable.

---

## [v0.9.12] - 2026-04-26

### Added
- **Auto-Bitrate Management**: Implemented resolution-aware bitrate selection (4M/8M/12M/20M) to optimize files for TikTok/Reels algorithms.
- **Subtle Sharpening Filter**: Added `--video-sharpen` flag to enhance clarity and texture detail in final renders.
- **NVENC Quality Tuning**: Switched to VBR (Variable Bitrate) mode with peak rate headroom for better motion handling.

---

## [v0.9.11] - 2026-04-26

### Fixed
- **Glitch Transition Resolution Bug**: Fixed an issue where the glitch teaser disappeared when using high-resolution rendering (2K/4K). The glitch video is now dynamically scaled to match the main video's output dimensions before concatenation.

---

## [v0.9.10] - 2026-04-26

### Added
- **Dynamic Render Resolution**: Added `--render-height` flag to allow custom output heights (e.g. `1080`, `1440`, `2160`, or `source`).
- **Smart Result Scaling**: Subtitles, layouts, and tracking windows now scale proportionally when rendering at high resolutions (2K/4K).
- **Download Verification**: Added real-time logging of the actual resolution and codec selected by `yt-dlp` to ensure quality targets are met.

### Fixed
- **AV1 Codec Incompatibility**: Explicitly excluded AV1 codec (`av01`) from download selection to prevent rendering crashes on platforms without hardware AV1 decoding (e.g., Colab T4). Prioritizes VP9 for high-res assets.

---

## [v0.9.9] - 2026-04-25

### Added
- **Video Quality Tuning Flags**: Added `--video-cq`, `--video-crf`, `--video-preset`, and `--video-scale-algo` for sharper output tuning on both normal and `--dynamic-split` rendering paths.

### Changed
- **Encoder Selection Integration**: `detect_video_encoder()` now respects runtime config tuning values while preserving backward-compatible defaults when flags are not provided.
- **Render Scaling Quality**: OpenCV resize operations in Studio rendering now use configurable interpolation (default `lanczos`) to preserve more detail after 16:9 → 9:16 crops.

---

## [v0.9.7] - 2026-04-23

### Changed
- **Studio Modularization (Non-Breaking)**: Refactored the monolithic `clipping/studio.py` into smaller internal modules under `clipping/studio/` (`core.py`, `helpers.py`, `ffmpeg_utils.py`) while keeping `clipping/studio.py` as the thin primary compatibility entry point.
- **Code Organization**: Moved internal rendering, subtitle, asset handling, and FFmpeg helper implementations into cohesive modules without changing CLI parameters, pipeline order, output naming, or public function contracts used by `runner.py`.

### Documentation
- **Docstring Coverage**: Added/expanded docstrings on public and non-trivial internal Studio functions to improve maintainability and onboarding without changing runtime behavior.

---

## [v0.9.5] - 2026-04-21

### Added
- **Manual Custom Hook Override**: Added `--hook-source` flag to use a specific external video file (.mp4) as the teaser hook for all generated clips.
- **Hook Tailoring**: Added `--hook-source-start` to define the exact starting point within the custom hook video.
- **Clean B-Roll Style**: Custom hooks now automatically skip subtitle rendering to preserve the original visual quality (ideal for quotes or cinematic assets).

---

## [v0.9.4] - 2026-04-21

### Added
- **Gemini JSON Caching**: The engine now automatically saves the raw Gemini AI analysis to `gemini_response.json` in the output directory.
- **Reproducibility Flag**: Added `--load-gemini-json` CLI argument to bypass AI generation and load results from a local file, enabling faster reproduction and debugging of specific clip layouts.

---

## [v0.9.3] - 2026-04-20

### Improved
- **Visual Merge Dashboard (Experimental)**: Added white bounding boxes, padded margins, and legend titles to the `--dev-mode-with-output-merge` view. 
- **Resolution Update**: Merged output resolution is now `2648x1220` to accommodate the new visual framing.
- **Note**: This enhanced styling is currently experimental. Users can revert to the standard side-by-side view from v0.9.2 if preferred.

---

## [v0.9.2] - 2026-04-20

### Added
- **Dual-Render Pipeline**: Added `--dev-mode-with-output` to generate both standard video and the dev dashboard simultaneously as two separate files.
- **Merged Dashboard**: Added `--dev-mode-with-output-merge` combining the standard output and the dev dashboard side-by-side into a single ultrawide video feed (2527x1080 resolution).

---

## [v0.9.1] - 2026-04-20

### Improved
- **Director's Console (Clear Window)**: Added a "spotlight" effect in Dev Mode where the active crop area is shown at 100% brightness while the background remains dimmed.
- **Dual Layout HUD**: Both Solo and Split crop boundaries are now visible simultaneously in Dev Mode, with high-contrast highlighting for the active layout.

---

## [v0.9.0] - 2026-04-20

### Added
- **Director's Console (Dev Mode)**: Implemented a professional debugging visualization for the `split-screen` / `dynamic-split` pipeline. Includes real-time HUD showing face counts, scene difference values, and layout switch hold timers.
- **Visual Stability Calibration**: Added yellow face-boxes and white crop outlines in dev-mode for precision tuning.

---

## [v0.8.9] - 2026-04-19

### Fixed
- **Instant Initial Layout**: Fixed a bug where even a solo shot would stay in split-screen for 2 seconds (default `switch-hold-duration`) at the very start of a clip. Now the system can make an instant correct layout decision at `t=0`.

---

## [v0.8.8] - 2026-04-19

### Improved
- **Enhanced Scene-Cut Sensitivity**: Lowered the visual difference threshold from 30 to 18 to better detect camera cuts in videos with dark themes/backgrounds.
- **Aggressive Face Merging**: Increased IoU overlap sensitivity to 0.2 to prevent near-face ghosting in close-up shots.

---

## [v0.8.6] - 2026-04-19

### Fixed
- **Instant Layout Reset on Scene Cuts**: Added a visual scene-cut detector that clears the layout stability history immediately when a camera cut occurs. This eliminates the "lag" where the video stayed in split-screen for ~1s after a cut to a solo shot.

---

## [v0.8.5] - 2026-04-19

### Added
- **Exposed Tracking Tuning Parameters**: Added new CLI flags for manual stability adjustment:
  - `--track-conf`: Confidence threshold for face detection.
  - `--track-smooth-window`: Frame window for majority-vote layout stability (includes time conversion guide in README).

---

## [v0.8.4] - 2026-04-19

### Added
- **Experimental Stability Filter for `--dynamic-split`**: Added three-layer protection against "ghost" split-screen triggers:
  - Higher YOLO confidence threshold (0.55).
  - IoU box merger to prevent duplicate face detections for the same person.
  - Majority-vote layout smoothing (12-frame window) to prevent flickering during dynamic transitions.

---

## [v0.8.3] - 2026-04-19

### Fixed
- **Off-Center Solo Crops**: Fixed the bug where speakers were off-center in full 9:16 solo mode within split-screen.
- **Aligned Tracking Parameters**: Split-screen tracking now uses identical default parameters (Deadzone, Smoothing, Step) as the standard hybrid mode for a consistent "feel".
- **Coordinate Overhaul**: Implemented absolute center-X tracking (`cx`) to support dynamic layout-independent centering.
- **Stability Tuning**: Improved logic to work better with `--face-detector yolo` for profile-heavy podcast scenarios.

---

## [v0.8.2] - 2026-04-19

### Added
- **Visual-Based Split Trigger** (`--split-trigger face`): Alternative way to decide when to split the screen.
  - Switches to Split layout when 2+ faces are detected.
  - Switches to Full layout when 1 face is detected.
  - **No HF_TOKEN required**: Can run without Speaker Diarization.
  - Highly efficient as it uses existing face tracking data.
- **Improved Resiliency**: Diarization helpers are now more robust when no speaker data is available.

---

## [v0.8.1] - 2026-04-19

### Added
- **Dynamic Split-Screen Mode** (`--dynamic-split`): New feature for split-screen layouts that automatically switches between full-screen and split-screen based on speaker activity. 
  - If 1 speaker is active, the system renders a full 9:16 crop on that speaker.
  - If 2+ speakers are active, the system renders the standard top-bottom split.
  - Includes a "hold duration" to prevent flickering during rapid dialogue.
- **Subtitle Tracking for Split-Screen**: Subtitles now correctly follow the speaker's face in both full and split layouts when using `--dynamic-split`.

---

## [v0.8.0] - 2026-04-19

### Fixed
- **Dev-Mode Subtitle Alignment**: Subtitles now dynamically follow the 9:16 tracking window in `--dev-mode`, ensuring they stay centered within the highlighted box rather than the full 16:9 frame.

---

## [v0.7.9] - 2026-04-18

### Added
- **Crosshair Tracking Lines** (`--track-lines`): New visualization feature that draws horizontal and vertical yellow lines extending from the face box to the boundaries of the 9:16 crop window. Automatically enabled in `--dev-mode`.

---

## [v0.7.8] - 2026-04-18

### Fixed
- **Dev-Mode Stability**: Fixed `UnboundLocalError: cannot access local variable 'frame_utama_siap'` that occurred in `--dev-mode` when B-roll transitions were triggered.

---

## [v0.7.7] - 2026-04-18

> ⚠️ **Experimental**: The dev-mode stabilizer visualization is currently experimental.

### Added
- **Developer Visualization Mode** (`--dev-mode`): New flag for 9:16 target ratio that renders a 16:9 context view. It visualizes the "Director's view" of the stabilization process by dimming the background outside the 9:16 crop, drawing boundary lines, and labeling tracking targets. Useful for fine-tuning AI tracking speed and deadzones.

---

## [v0.7.6] - 2026-04-18

### Added
- **Face Detection Visualization**: Introduced the `--box-face-detection` CLI flag. This draws a yellow bounding box around every detected face in the source frame, with smooth linear interpolation between detection intervals. Useful for debugging face tracking accuracy.

---

## [v0.7.5] - 2026-04-18

### Added
- **Configurable Tracking Parameters**: Exposed internal camera tracking constants as CLI flags. If not provided, the system defaults to the optimized values introduced in v0.7.4.
  - `--track-step`: Face detection frequency in seconds.
  - `--track-deadzone`: Camera deadzone ratio.
  - `--track-smooth`: Camera smoothing/catch-up factor.
  - `--track-jitter`: Micro-jitter pixel threshold.
  - `--track-snap`: Jump threshold for hard cuts between speakers.

---

## [v0.7.4] - 2026-04-18

### Improved
- **Optimized Face Tracking & Camera Responsiveness**: Fine-tuned internal camera parameters for tighter and faster centering during face tracking.
  - **Higher Detection Frequency**: Increased face check rate to every 0.25s (previously 0.5s) to reduce camera lag in dynamic scenes.
  - **Tighter Deadzone**: Reduced the safe "no-move" zone to 15% (previously 25%), ensuring the subject stays closer to the center of the frame.
  - **Responsive Catch-up**: Increased smoothing speed to 30%, making the camera follow movement more assertively while maintaining fluid motion.
  - **Micro-jitter Prevention**: Increased the jitter threshold to 5px to ensure a steady shot despite high-frequency AI detection updates.

---

## [v0.7.3] - 2026-04-17

### Added
- **No-Subs Mode** (`--no-subs`): New flag to disable subtitle rendering in the final video output. The transcription process (Whisper) still runs to enable AI analysis and ranking, but the text is not burned into the video. Useful for creators who want clean B-roll or their own manual captioning later.

---

## [v0.7.2] - 2026-04-13

### Improved
- **Multi-Speaker Multi-Scene Podcast Support**: Both `--split-screen` and `--camera-switch` now handle podcast formats with **3+ speakers across multiple scenes** (e.g., 2 speakers in one camera shot + 1 speaker in a separate solo shot). Use `--diarization-speakers 3` to enable.
  - **Split-Screen**: Per-speaker frozen frame cache — each speaker now has their own fallback crop instead of a single shared one. Both panels (top & bottom) can independently fall back to their speaker's last valid frame when the speaker is not visible in the current scene.
  - **Camera-Switch**: Scene-aware simultaneous speech — when 2+ speakers talk simultaneously but are in **different scenes** (one is solo-scene type), the system stays on the current speaker instead of switching to blurred pillarbox. Wide-shot only triggers when all active speakers share the same physical frame.
  - **Hybrid Visual Auto-Detection**: Added the `auto` option (which is now the default) for `--diarization-speakers`. When set to `auto`, the system performs a rapid visual scan of 20 sampled frames to find the maximum number of people physically appearing together. This number is then injected dynamically into Pyannote as a boundary guide, optimizing accuracy and significantly reducing "over-segmentation" issues.
  - **Split-Screen**: Refactored panel rendering into a reusable `_build_panel()` helper; both panels now use identical fallback logic.

### Notes
- Backward compatible with existing 2-speaker podcast workflows — no changes needed for standard usage.
- For 3-speaker podcasts, set `--diarization-speakers 3` to let Pyannote detect all speakers correctly.

---

## [v0.7.1] - 2026-04-08

### Added
- **TikTok Indonesian Metadata Support**: Added new fields `tiktok_title_id` and `tiktok_caption_id` specifically for Indonesian-localized TikTok content.
- **Enhanced Validations**: Added warnings if English fields contain Indonesian text or if Indonesian fields contain non-Indonesian text to ensure strict locale compliance.
- **Enriched Preview**: Updated `print_preview()` to display the new TikTok ID fields in the CLI output.

---

## [v0.7.0] - 2026-04-06

> ⚠️ **Experimental**: The camera-switch feature in this version is experimental and may be rolled back or undergo significant changes in future updates.

### Added
- **Camera-Switch Mode** (`--camera-switch`): New full 9:16 rendering mode for podcast-style videos. Uses Pyannote speaker diarization to detect who is speaking at each moment and automatically switches the crop to focus on the active speaker — similar to a live director cutting between camera angles.
  - **Single speaker active** → full 9:16 crop centred and face-tracked on that speaker
  - **Both speakers simultaneously** → **blurred pillarbox** (original 16:9 frame centred with blurred background filling the 9:16 canvas — no black bars)
  - **No one speaking** → holds on the last active speaker
  - **Minimum hold duration** (`--switch-hold-duration`, default `2.0` s) prevents flickering when speakers alternate rapidly
- **Blurred Pillarbox Helper** (`_make_blurred_pillarbox`): Internal renderer that produces TikTok/Reels-style blurred letterbox/pillarbox by using a scaled + Gaussian-blurred version of the source frame as background, with the original frame composited at the centre.
- **`get_active_speakers()` in `diarization.py`**: New helper that returns *all* speakers active at a given timestamp (vs. the existing `get_active_speaker()` which returns only the first). Enables detection of simultaneous speech for the blurred pillarbox transition.

### Changed
- **Diarization trigger in `runner.py`**: Speaker diarization is now also triggered when `--camera-switch` is active (previously only triggered for `--split-screen`).

### Notes
- `--camera-switch` and `--split-screen` are mutually exclusive; if both flags are passed, `--split-screen` takes precedence.
- Requires `HF_TOKEN` set in `.env` (same as split-screen).

---

## [v0.6.3] - 2026-04-06

### Fixed
- **Pyannote 3.1 Compatibility**: Fixed `'DiarizeOutput' object has no attribute 'itertracks'` by correctly extracting the `Annotation` object from the newer `DiarizeOutput` wrapper in `clipping/diarization.py`.

---

## [v0.6.2] - 2026-04-06

### Fixed
- **Diarization Robustness**: Fixed `'DiarizeOutput' object has no attribute 'itertracks'` by adding logic to handle wrapped annotation objects in newer Pyannote versions and adding debug diagnostic info.

---

## [v0.6.1] - 2026-04-06

### Fixed
- **Pyannote API Compatibility**: Fixed `Pipeline.from_pretrained() got an unexpected keyword argument 'use_auth_token'` error by updating to the newer `token` parameter, with automatic fallback to `use_auth_token` for older versions.

---

## [v0.6.0] - 2026-04-06

> ⚠️ **Experimental**: The split-screen feature in this version is experimental and may be rolled back or undergo significant changes in future updates. Use with discretion.

### Added
- **Podcast Split-Screen Mode**: Introduced `--split-screen` flag that activates automatic **Pyannote speaker diarization** to detect 2 speakers in podcast-style videos. When enabled on `9:16` ratio, the renderer produces a **top-bottom split-screen** layout where each panel independently face-tracks a different speaker. The active speaker's panel is highlighted with a yellow border while the inactive speaker's panel is subtly darkened.
- **Diarization Module**: New `clipping/diarization.py` module powered by `pyannote/speaker-diarization-3.1` with GPU acceleration support, automatic segment merging, and active speaker lookup.
- **CLI Parameters**: Added `--split-screen` (enable split-screen mode) and `--diarization-speakers` (set expected number of speakers, default 2).
- **Graceful Fallback**: If diarization fails (missing `HF_TOKEN`, model error, or only 1 speaker detected), the system automatically falls back to the standard single-panel renderer.

### Dependencies
- Added `pyannote.audio`, `torch`, `torchaudio` to `requirements.txt`.

---

## [v0.5.3] - 2026-04-05

### Fixed / Added
- **Decoupled Subtitle Fetching**: Completely separated the video downloader from the subtitle downloader in `yt-dlp`. Subtitles are now independently grabbed utilizing `skip_download: True`. This ensures that even if YouTube blocks the subtitle request (`HTTP Error 429: Too Many Requests`), the video will still be downloaded without interruption, falling back to Whisper flawlessly.
- **Multilingual Priority Ladder**: Implemented a sequential priority loop that searches for English (`en`) subtitles first, followed by Indonesian (`id`) if unavailable. `runner.py` now supports automatic regional `.json3` mapping via glob regex matching.

---

## [v0.5.2] - 2026-04-05

### Fixed
- **JSON3 Word-Level Slicing**: Upgraded the YouTube `json3` subtitles parsing system to intelligently split broader subtitle sentences into isolated space-separated characters while distributing original timestamps evenly. This ensures kinetic karaoke annotations emphasize authentically, precisely matching `faster-whisper`'s per-word word tracking level.

---

## [v0.5.1] - 2026-04-05

### Fixed
- **JSON3 Text Sanitizer**: Implemented a regex sanitizer for YouTube auto-generated captions (`parse_youtube_json3_subs`) to automatically strip unprintable glyphs, emojis, music notes, and zero-width identifiers (e.g. `\u200b`). This prevents `FFmpeg` from crashing during the subtitle burn-in phase due to unsupported font fallbacks (`failed to find any fallback with glyph`).

---

## [v0.5.0] - 2026-04-05

### Added
- **YouTube DLP Subtitles**: Added the `--use-dlp-subs` flag to prioritize parsing YouTube's built-in manual and auto-generated `json3` subtitles, completely bypassing `faster-whisper` and drastically speeding up the audio-transcription phase of the clipping pipeline.

---

## [v0.4.2] - 2026-04-05

### Added
- **Gemini Fallback Model**: Added robust automatic fallback mechanism to retry with a secondary AI model (`--gemini-fallback-model`) if the main Gemini content engine exhausts its retry limits.

---

## [v0.4.1] - 2026-04-05

### Added
- **YOLOv8 GPU Face Tracking**: Integrated PyTorch-based YOLO tracking (via `ultralytics`) as a high-powered alternative for face cropping (`--face-detector yolo`). Features auto-downloading of models (`8n`, `8s`, `8m`, `8n_v2`, `9c`) from Hugging Face for dynamic GPU execution.

---

## [v0.4.0] - 2026-04-05

### Added
- **Standalone YouTube Auto-Uploader**: Created a dedicated CLI (`scripts/run_upload.py`) with a `youtube_uploader` package for automated background uploading and scheduling without interrupting the rendering pipeline.

### Changed
- **Centralized Outputs Directory**: Refactored the engine (`config.py`, `studio.py`, `runner.py`) so all generated media, thumbnails, and manifests are now neatly sandboxed inside an `outputs/` folder.
- **MediaPipe Tracking Upgrade**: Upgraded the smart auto-framing AI from the basic short-range model to the more robust `BlazeFace (Full-Range)` model. This resolves face-loss issues on wide-shot inputs and podcast frames.
- **Typographic Sweet Spots**: Fine-tuned default subtitles margins and CSS scaling (adjustable in `config.py`).

### Removed
- Deprecated and removed the obsolete `v2-youtube-clipping.ipynb` legacy notebook.

---

## [v0.3.0] - 2026-04-04

### Added
- **Modular CLI Architecture**: Completely refactored the project from a monolithic Jupyter Notebook into a clean, CLI-based Python project (`main.py` & `clipping/` package).
- **Dynamic Scaling & Font Pairing (Kinetic Typography)**: Specific core words within the running subtitles now scale dynamically for emphasis (e.g., "I eat *RICE*").
- **Contextual B-roll Injection**: The system now automatically fetches and splices contextual B-roll footage from Pexels based on relevant keywords spoken in the clip.
- **Multi-language Documentation**: Added `README.md` (English) and `docs/README_ID.md` (Indonesian), complete with execution guides for Google Colab.
- **Environment Management**: Introduced `.env` support to securely manage API keys, removing hardcoded/Colab userdata from the core logic.

### Changed
- **Gemini Model**: Configured support for both `gemini-3-flash-preview` and `gemini-2.5-flash` via config parameters.
- **Dependencies**: Streamlined dependency management, supporting both `uv` package manager and standard `requirements.txt` / `pyproject.toml`.

---

## [Planned / Upcoming Features]

- **[Planned] Wefluence Integration**: Building an automated batch clipping system that pulls source videos directly from Google Drive and YouTube, crafting compelling video compilations.
- **[Done → v0.7.0] Auto Camera Switch (Full 9:16)**: Implemented as `--camera-switch` flag with blurred pillarbox for simultaneous speech.
- **[Planned] 16:9 Speaker Switch**: Automatic Active Speaker detection for 16:9 that performs full frame cuts/switches (Speaker A / Speaker B / Wide Shot).
