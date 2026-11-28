# opensource-clipping

Render one video that the customer has permission to process. The source is an attached MP4 or a public YouTube video supplied in the structured parameter `youtube_url`.

Read one to three intervals from `params.ranges` in request order. Each interval has `start` and `end`, measured from the beginning of the source in seconds or timestamps such as `06:00` and `01:06:00.5`. Each end must follow its start. If ranges are omitted, use 0.2 to 59.6 seconds.

Center-crop each interval to 9:16 and encode to 720 × 1280. Keep the source audio when present. Use the public video's original-language captions where available, with `params.subtitle_language` as an optional language preference. Use multilingual Faster-Whisper medium with automatic device selection and FP16 on CUDA when a usable caption source is unavailable. Keep silence free of invented captions.

Place subtitles on the clip timeline. Deliver `clip.mp4`, `thumbnail.jpg` and, for an interval with captions, `clip.srt`. Append `_2` or `_3` before the extensions for additional intervals. Deliver `transcript.json` with source-clock cues and coverage, plus `metadata.json` with the ordered clips, their times and filenames. Report success after verifying the complete set.
