# CLI reference

[README](../README.md) · **English** · [Bahasa Indonesia](CLI_REFERENCE_ID.md)

Run `python main.py --help` to see the options in your checkout. This guide covers the [clipping CLI](../main.py). The [argument parser](../clipping/config.py) defines the accepted flags. Notebook settings, environment variables and AI profiles can change the defaults shown here.

```bash
python main.py --url "VIDEO_URL" --clips 3 --ratio 9:16
```

Replace `VIDEO_URL` with the video link. Quote URLs and paths that contain spaces or shell characters. Pass switches such as `--cleanup-source` without a value. **Off** means the switch is absent, so subtitles appear by default when `--no-subs` is off.

**Find options by topic**

- [Sources and batches](#sources-and-batches) · [Video quality](#video-quality) · [Transcription and subtitles](#transcription-and-subtitles)
- [AI providers and models](#ai-providers-and-models) · [Local vLLM](#local-vllm) · [Transcript analysis and recovery](#transcript-analysis-and-recovery) · [Token budgets and quotas](#token-budgets-and-quotas)
- [Gaming layout](#gaming-layout) · [Podcast cameras](#podcast-cameras) · [Face tracking](#face-tracking) · [Preview and debugging](#preview-and-debugging)
- [Hooks and trimming](#hooks-and-trimming) · [Music and effects](#music-and-effects) · [Voice-over](#voice-over) · [Watermarks](#watermarks)

## Sources and batches

| Option | Default | Usage |
|---|---|---|
| `--help`, `-h` | — | Print help and exit. No URL is needed. |
| `--url`, `-u` | Required | Supply one URL or several separated by spaces after a single `--url`. The CLI processes them in order. |
| `--source` | `youtube` | Choose one platform for the entire batch. Supported values are `youtube`, `tiktok`, `instagram`, `gdrive`. |
| `--tiktok` | Off | Deprecated. Select TikTok with `--source tiktok`. The old switch overrides `--source` if both are present. |
| `--yt-cookies` | — | Give yt-dlp a browser name such as `firefox` or the path to a Netscape `cookies.txt` file. Keep the file private. |
| `--clips`, `-n` | `7` | Request a positive number of highlights per video. The AI may find fewer suitable moments. |
| `--source-height` | `max` | Choose `max` for the highest available quality or a positive pixel limit such as `720` or `1080` for downloads. |
| `--cleanup-source` | Off | Delete the downloaded MP4, its JSON3 captions and temporary audio after all selected clips are saved, before the next URL. Failed, partial and empty renders keep the source. |
| `--reuse-source-video` | — | Read an existing, nonempty MP4 with exactly one original URL. Run from a fresh working directory. The MP4 must be outside that directory’s `outputs/` and cannot sit directly in the working directory. Incompatible with `--cleanup-source`. |

**Save disk space during a batch.** Each video gets its own folder under `outputs/`. The CLI writes `outputs/batch_manifest.json` at the end of the batch. A single URL uses `outputs/` directly. The [Kaggle gaming notebook](../notebooks/opensource-clipping-gaming.ipynb) enables cleanup by default for new downloads.

```bash
python main.py --url "URL_1" "URL_2" --clips 3 --source-height 1080 --cleanup-source
```

**Retry after an AI failure.** Open a new working directory and replace the example paths with the actual script and saved video paths. Keep any `video_asli.*.json3` files beside the MP4. This command reuses the media and runs analysis in the new directory.

```bash
python "/path/to/main.py" --url "VIDEO_URL" --reuse-source-video "/previous/video_asli.mp4" --use-dlp-subs --clips 3
```

## Video quality

| Option | Default | Usage |
|---|---|---|
| `--ratio`, `-r` | `9:16` | Set the output aspect ratio. Choose `9:16`, `16:9`, `1:1`, `3:4`, `4:5`. |
| `--render-height` | `1080` | Set the short edge in pixels. At `9:16`, `1080` gives 1080×1920. Use `source` to take the input height as the short edge. |
| `--video-bitrate` | `auto` | Choose `auto` to scale with resolution or specify a target such as `8M`. |
| `--video-cq` | `23` | Set constant quality for NVENC. Lower values favor detail and usually increase file size. |
| `--video-crf` | `20` | Set the libx264 quality factor. Lower values favor detail. |
| `--video-preset` | `auto` | Keep `auto` or choose a preset for your encoder, such as `p4` for NVENC or `fast` for libx264. |
| `--video-scale-algo` | `lanczos` | Choose the resizing algorithm. Options are `lanczos`, `bicubic`, `bilinear`, `area`. |
| `--video-sharpen` | Off | Apply a mild sharpening filter during rendering. |

## AI providers and models

For the shared AI settings, explicit `--ai-*` options take priority over environment variables, then the profile, then built-in defaults. See [AI providers](providers.md) for setup, credentials and environment variable names.

| Option | Default | Usage |
|---|---|---|
| `--ai-provider` | `gemini` | Select the analysis provider from `gemini`, `nvidia`, `vllm`, `litellm`. |
| `--ai-model` | Provider model | Set the model ID for the selected provider. This takes priority over the provider-specific model flag. |
| `--ai-profile` | — | Load a [profile](../clipping/providers/profiles) by name. Bundled profiles are `gemini-default`, `groq-gpt-oss-120b` and `vllm-local`. Match the provider to the profile. |
| `--gemini-model` | `gemini-3-flash-preview` | Choose a Gemini model. Set `GOOGLE_API_KEY` for live calls. |
| `--gemini-fallback-model` | `gemini-2.5-flash` | Choose a fallback for Gemini narration and older clients. Shared highlight analysis stays on the selected model. |
| `--nvidia-model` | `deepseek-ai/deepseek-v4-pro` | Set the NVIDIA NIM model ID. Live analysis requires `NVIDIA_API_KEY`. |
| `--litellm-model` | `LITELLM_MODEL` | Use a provider-prefixed ID such as `groq/openai/gpt-oss-120b`. Install `requirements/litellm.txt` and supply the provider key. |

## Local vLLM

Start the server first. The CLI connects to the model it serves. See the [Kaggle vLLM guide](KAGGLE_VLLM.md) for server setup.

| Option | Default | Usage |
|---|---|---|
| `--vllm-model` | `google/gemma-4-E2B-it-qat-w4a16-ct` | Match the server’s model ID or alias. `VLLM_MODEL` overrides the built-in default. |
| `--local-base-url` | `http://127.0.0.1:8001` | Set the server URL with or without `/v1`. Also configurable via `VLLM_BASE_URL`. |
| `--local-max-tokens` | `4096` | Set the vLLM output budget in tokens. `VLLM_MAX_TOKENS` also sets it. An explicit `--ai-max-output-tokens` wins for shared analysis. |
| `--local-context-limit` | — | Cap the client context in tokens, also via `VLLM_CONTEXT_LIMIT`. The server’s actual limit still applies. |
| `--local-timeout` | `900` | Set the vLLM time budget in seconds, including retries. Also available as `VLLM_TIMEOUT`. |
| `--vllm-chunk-transcript` | Off | Legacy shorthand for `--ai-chunk-mode always` across all providers. An explicit `--ai-chunk-mode` wins. |
| `--vllm-shortlist` | Off | Rank candidates across transcript windows and prepare metadata for one winner. Requires `--ai-provider vllm --clips 1`. |

```bash
python main.py --url "VIDEO_URL" --ai-provider vllm --clips 1 --vllm-shortlist --whisper-device cpu
```

## Transcript analysis and recovery

| Option | Default | Usage |
|---|---|---|
| `--ai-chunk-mode` | `auto` | `auto` splits long transcripts when needed. `always` splits whenever possible. `off` keeps the transcript together and disables splitting on overflow. |
| `--ai-strategy` | `auto` | `full` requests metadata for each window. `shortlist` ranks candidates first and requests metadata for winners. `auto` chooses the strategy based on the request. |
| `--ai-chunk-overlap` | `300` | Set the approximate number of tokens shared by adjacent windows. Use `0` for no overlap. |
| `--ai-shortlist-candidates` | `3` | Set the number of candidates requested per window before final selection. |
| `--no-replay-heatmap` | Off | Ignore [YouTube replay peaks](YOUTUBE_REPLAY_HEATMAP.md). By default the AI uses them when available. |
| `--ai-resume` | Off | Reuse completed work from a compatible `ai_checkpoint.json` in the same output folder. The transcript, model and settings must match. |
| `--load-gemini-json` | Off | Skip highlight selection by loading `gemini_response.json` from each video’s output folder. The file keeps this name across providers. Voice-over can still call a model. |

**Which file do you have?** Use `--reuse-source-video` for a saved MP4, `--ai-resume` for partial analysis or `--load-gemini-json` for completed selections. The last two options still need a video source. A fresh retry folder starts without the earlier checkpoint.

## Token budgets and quotas

Set limits to match your account. The four quota flags accept a positive integer or `unlimited`. An omitted quota is unknown. These settings govern local scheduling and cannot raise provider limits.

| Option | Default | Usage |
|---|---|---|
| `--ai-context-window` | — | Specify the verified model context size in tokens, including input and output. |
| `--ai-request-budget` | — | Cap total tokens per request, including instructions, transcript, schema, output reserve and margin. |
| `--ai-max-output-tokens` | `2048` | Reserve output tokens per analysis request. A provider setting or profile can change the default. |
| `--ai-shortlist-max-tokens` | `512` | Set a smaller output budget for shortlist selection, capped by the analysis output budget. |
| `--ai-safety-margin` | `64` | Reserve at least this many extra tokens per request. Accepts zero or a positive integer. |
| `--ai-request-byte-limit` | — | Limit the serialized messages and schema in bytes. Accepts a positive integer or `unlimited`. |
| `--ai-tpm` | — | Limit tokens per minute. |
| `--ai-rpm` | — | Limit requests per minute. |
| `--ai-tpd` | — | Limit tokens per day. |
| `--ai-rpd` | — | Limit requests per day. |
| `--ai-concurrency` | `1` | Record the requested concurrency. The current scheduler still sends requests one at a time, even for values above `1`. |
| `--ai-request-timeout` | Provider setting | Set a positive timeout in seconds for each AI call. |
| `--ai-job-timeout` | — | Limit the entire AI analysis for one video in seconds, including waits and retries. vLLM uses `--local-timeout` by default. |

```bash
python main.py --url "VIDEO_URL" --ai-chunk-mode auto --ai-request-budget 6000 --ai-max-output-tokens 2000 --ai-resume
```

**When a request fails**, check `ai_run_meta.json` for attempts and waits. Temporary errors can trigger up to two retries per request. A `paused_daily_quota` checkpoint means analysis stopped for that video. Wait for quota to return before retrying. The batch can still move on to other URLs. Check `outputs/llm_usage.json` for usage across videos.

## Transcription and subtitles

| Option | Default | Usage |
|---|---|---|
| `--use-dlp-subs` | Off | For YouTube, try manual or automatic JSON3 captions before Whisper. With `--reuse-source-video`, look beside the MP4. Omit this flag for other platforms. |
| `--whisper-model` | `medium` | Choose a Faster-Whisper model such as `small` or `medium`. |
| `--whisper-device` | `auto` | Choose `cuda`, `cpu` or `auto`. Use `cpu` to leave the GPU free for a local model. |
| `--whisper-compute-type` | `float16` | Choose a compute type such as `float16`, `float32` or `int8`. On CPU, the CLI maps `float16` to `int8`. |
| `--no-subs` | Off | Hide captions in the rendered video. Highlight selection still uses the transcript. |
| `--no-karaoke` | Off | Display plain captions without highlighting the current word. |
| `--words-per-sub` | `5` | Limit the number of words in each subtitle group. |
| `--font-style` | `HORMOZI` | Choose a caption preset from `DEFAULT`, `STORYTELLER`, `HORMOZI`, `CINEMATIC`. Use the uppercase spelling shown. |
| `--advanced-text` | Off | Animate words in the main clip with kinetic typography. |
| `--advanced-text-hook` | Off | Animate the text in the hook intro. |

## Gaming layout

Gaming Split requires `--ratio 9:16`. Leave out `--split-screen`, `--dynamic-split` and `--camera-switch`. For crop examples and previews, see the [Gaming Mode guide](GAMING_MODE.md).

| Option | Default | Usage |
|---|---|---|
| `--layout` | `standard` | Use `standard` for normal framing or `gaming-split` for a webcam above centered gameplay. The following four controls apply to Gaming Split. |
| `--facecam-roi` | `auto` | Detect a side webcam with `auto` or set `x:y:width:height` in source pixels, measured from the top left. Width and height must each be at least 2 pixels. The rectangle applies to every URL. |
| `--top-ratio` | `0.35` | Set the webcam’s share of the frame height, strictly between 0 and 1. For example, `0.35` allocates 35% to the webcam. |
| `--auto-facecam-height` | Off | Fit the top panel to the webcam aspect ratio per clip, overriding the manual height. |
| `--game-crop` | `1:1` | Center-crop the game to `1:1` for a wider view or `3:4` for a tighter view before filling the lower panel. |

```bash
python main.py --url "VIDEO_URL" --clips 3 --ratio 9:16 --layout gaming-split --auto-facecam-height --game-crop 1:1 --use-dlp-subs --no-hook
```

## Podcast cameras

Use portrait or square output. Select a split layout or a single moving camera. When both are enabled, a usable split layout takes priority. Audio-based speaker identification requires `HF_TOKEN`. The face-based split example below uses visible faces instead.

| Option | Default | Usage |
|---|---|---|
| `--split-screen` | Off | Place two speakers in separate panels. Use the split controls below to adjust the framing. |
| `--dynamic-split` | Off | With `--split-screen`, switch between one full frame and two panels as the scene changes. |
| `--split-trigger` | `diarization` | Use `diarization` to follow speech or `face` to count visible faces. |
| `--diarization-speakers` | `auto` | Use `auto` to estimate the number of speakers visually or supply a count such as `3` for audio diarization. |
| `--split-zoom` | `1.0` | Set the manual panel zoom factor. `1.0` keeps the original scale. |
| `--split-v-align` | `0.5` | Align the panels vertically from `0.0` at the top through `0.5` at the center to `1.0` at the bottom. |
| `--split-auto-zoom` | Off | Zoom each panel automatically to isolate a speaker. |
| `--split-max-zoom` | `2.5` | Cap the magnification applied by `--split-auto-zoom`. |
| `--camera-switch` | Off | Switch one full-frame crop to the active speaker using audio diarization. |
| `--switch-hold-duration` | `2.0` | Set the minimum seconds to stay with a speaker before switching. |
| `--switch-blend-duration` | `0.0` | Set transition time in seconds. Use `0` for a hard cut or `0.2` for a 200 ms blend. |

```bash
python main.py --url "VIDEO_URL" --ratio 9:16 --split-screen --dynamic-split --split-trigger face --split-auto-zoom
```

## Face tracking

| Option | Default | Usage |
|---|---|---|
| `--face-detector` | `mediapipe` | Choose `mediapipe` for CPU detection or `yolo` to use a GPU when available. |
| `--yolo-size` | `8m` | Select a model for `--face-detector yolo` from `8n`, `8s`, `8m`, `8n_v2`, `9c`. |
| `--static-crop` | Off | Keep a fixed center crop instead of tracking faces for `1:1`, `3:4` or `4:5`. |
| `--track-step` | `0.25` | Set the interval between face detections in seconds. Larger values sample fewer frames. |
| `--track-deadzone` | `0.15` | Set the fraction of the frame where the subject can move without moving the crop. |
| `--track-smooth` | `0.30` | Control how quickly the crop catches up with a moving face. |
| `--track-jitter` | `5` | Ignore small shifts below this threshold in pixels. |
| `--track-snap` | `0.25` | Jump directly to a new face when movement exceeds this fraction of the frame width. |
| `--track-conf` | `0.55` | Set the YOLO confidence threshold for split-screen detection. Raise it to filter weaker matches. |
| `--track-smooth-window` | `12` | Set how many frames of face counts inform each dynamic split decision. |
| `--scene-cut-threshold` | `18` | Set the scene-change threshold for resetting tracking with `--dynamic-split --split-trigger face`. |
| `--track-iou-threshold` | `0.2` | Set the overlap threshold for merging duplicate YOLO face boxes in split-screen mode. |

## Preview and debugging

Choose one preview mode at a time. Gaming Split rejects combinations of the three `--dev-mode` variants. Saving a separate preview uses additional disk space.

| Option | Default | Usage |
|---|---|---|
| `--dev-mode` | Off | Render a tracking preview. Gaming Split shows detections and both crop areas. |
| `--dev-mode-with-output` | Off | Save the finished clip and the tracking preview as separate video files. |
| `--dev-mode-with-output-merge` | Off | Combine the finished view and tracking preview side by side in one wide video. |
| `--box-face-detection` | Off | Draw yellow boxes around detected faces to check tracking. |
| `--track-lines` | Off | Draw guide lines from the face box to the frame edges. |

## Hooks and trimming

| Option | Default | Usage |
|---|---|---|
| `--no-hook` | Off | Disable the standard teaser. If you also pass `--hook-v2`, the multi-part intro still plays. |
| `--hook-duration` | `3` | Set the standard teaser duration in whole seconds. |
| `--hook-source` | — | Use a custom MP4 from a local path or Google Drive URL. |
| `--hook-source-start` | `0.0` | Start the custom teaser at this offset in seconds, measured from the start of the custom MP4. |
| `--hook-v2` | Off | Build an intro from several short excerpts with flash or glitch transitions. This takes priority over the standard teaser. |
| `--hook-v2-items` | `3` | Request this many short excerpts for Hook V2. For example, use `4` for four moments. |
| `--hook-v2-style` | `controversial_fast_glitch` | Give the AI a style hint for selecting the opening excerpts. Quote hints that contain spaces. |
| `--white-flash-duration` | `0.12` | Set the Hook V2 flash duration in seconds. Fractional values are allowed. |
| `--no-segment-trim` | Off | Keep the entire interval between the selected start and end, ignoring the AI’s `keep_segments` list. |
| `--silence-trim` | Off | Ask the AI to remove longer pauses more aggressively. Leave segment trimming enabled for this to take effect. |

```bash
python main.py --url "VIDEO_URL" --hook-v2 --hook-v2-items 4 --white-flash-duration 0.12 --silence-trim
```

## Music and effects

| Option | Default | Usage |
|---|---|---|
| `--no-broll` | Off | Skip supplementary footage from Pexels. To include it, set `PEXELS_API_KEY` and leave this switch off. |
| `--no-bgm` | Off | Disable background music. To provide tracks, put MP3 files in the appropriate [music folders](../assets/bgm/README.md). |
| `--bgm-mode` | `ducking` | Choose `ducking` to lower music during speech or `background` to keep the music level steady. |
| `--edge-glow` | Off | Extend the glow around the frame from the narration intro to the entire clip. |
| `--edge-glow-mode` | `smooth` | Choose `default` for a ten-second loop, `smooth` for a speed-adjusted loop or `full` to render the whole effect without looping. |

## Voice-over

| Option | Default | Usage |
|---|---|---|
| `--voiceover` | Off | Generate commentary and synthesize it with `edge-tts`. Gemini and NVIDIA analysis use Gemini for the script. vLLM and LiteLLM use the selected provider. |
| `--voiceover-lang` | `en` | Choose the script language, `en` for English or `id` for Indonesian. Select a matching voice separately. |
| `--voiceover-voice` | `en-GB-MaisieNeural` | Set the `edge-tts` voice ID, for example `id-ID-ArdiNeural` for Indonesian. |
| `--voiceover-style` | `analysis` | Choose the commentary style from `analysis`, `reaction`, `lesson`, `summary`. |
| `--voiceover-length` | `short` | Target 5–15 seconds with `short`, 20–40 with `normal` or 40–60 with `long`. |
| `--voiceover-volume` | `1.0` | Multiply the narration volume by this factor. `1.0` keeps the original narration level and `0` mutes it. |
| `--original-volume` | `0.15` | The CLI stores this source-audio level, but the current [voice-over mix](../clipping/studio/core.py) does not apply it. |

```bash
python main.py --url "VIDEO_URL" --voiceover --voiceover-lang id --voiceover-voice id-ID-ArdiNeural --voiceover-style reaction
```

## Watermarks

| Option | Default | Usage |
|---|---|---|
| `--watermark` | Off | Enable a watermark. Supply either `--text` or `--image`. Text takes precedence if both are supplied. |
| `--text` | — | Give the watermark text. Quote names that contain spaces. |
| `--image` | — | Point to an existing `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp` or `.tiff` file. A transparent PNG works well for logos. |
| `--opacity` | `70` | Set opacity as an integer from 1 to 100 percent. `100` is fully opaque. |
| `--position` | `center-right` | Choose an anchor from `top-left`, `top-center`, `top-right`, `center-left`, `center`, `center-right`, `bottom-left`, `bottom-center`, `bottom-right`. |
| `--padding` | `0` | Set the distance from the nearest edge in pixels. Use zero or a positive integer. |
| `--watermark-font-size` | `0` | Set text size in pixels. `0` uses automatic sizing, about 3% of the frame height. |
| `--watermark-scale` | `15` | Set the logo height as an integer from 1 to 100 percent of the frame height. |

```bash
python main.py --url "VIDEO_URL" --watermark --text "Channel Name" --position bottom-right --opacity 70 --padding 24
```
