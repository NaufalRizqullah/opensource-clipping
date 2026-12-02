# opensource-clipping

Render one video that the customer has permission to process. The source is an attached MP4 or a public YouTube video supplied in the structured parameter `youtube_url`.

For YouTube use the best available source up to 1080p. An explicit `params.source_height` of 1440 (2K) or 2160 (4K) raises the limit. Choose the highest available lower resolution when needed.

Read one to three intervals from `params.ranges` in request order. Each interval has `start` and `end`, measured from the beginning of the source in seconds or timestamps such as `06:00` and `01:06:00.5`. Each end must follow its start. For a YouTube URL without ranges, use local Qwen3-4B GGUF through llama.cpp to select up to `params.clips` distinct 20–60 second highlights across the full transcript. The count is an integer from 1 to 3 and defaults to 1. Rank by score and include each title, reason and source times in metadata. Report the returned count and explain any shortfall. An MP4 without ranges uses the default 0.2 to 59.6 seconds.

Center-crop each interval to 9:16 and encode to 720 × 1280. Keep the source audio when present. Use the public video's original-language captions where available, with `params.subtitle_language` as an optional language preference. Use multilingual Faster-Whisper medium with automatic device selection and FP16 on CUDA when a usable caption source is unavailable. Keep silence free of invented captions.

Use `params.font_style` for the burned-in subtitles and cover typography. Supported styles are CLASSIC (default), HORMOZI and CINEMATIC. Each manual range can override the style with `font_style` and reuse a previous Qwen title via `title`. For automatic highlights, use the selected Qwen title on each cover.

Place subtitles on the clip timeline. Deliver `clip.mp4`, `thumbnail.jpg` and, for an interval with captions, `clip.srt`. Append `_2` or `_3` before the extensions for additional intervals. Deliver `transcript.json` with source-clock cues and coverage, plus `metadata.json` with the ordered clips, their times and filenames. Report success after verifying the complete set.
