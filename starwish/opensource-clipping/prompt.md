# opensource-clipping

Render one video that the customer has permission to process. The source is an attached MP4 or a public YouTube video supplied in the structured parameter `youtube_url`.

For YouTube use the best available source up to 1080p. An explicit `params.source_height` of 1440 (2K) or 2160 (4K) raises the limit. Choose the highest available lower resolution when needed.

When `params.broll` is supplied, use the first 3, 4 (default), or 5 seconds of the named MP4 attachment. Center it in the edited main section by default. With placement `qwen`, match the supplied footage description to dialogue after silence trimming. Skip the cutaway if no passage fits. Keep the hook, audio and captions intact. B-roll is off when omitted.

Read one to three intervals from `params.ranges` in request order. Each interval has `start` and `end`, measured from the beginning of the source in seconds or timestamps such as `06:00` and `01:06:00.5`. Each end must follow its start. For a YouTube URL without ranges, use local Qwen3-4B GGUF through llama.cpp to select up to `params.clips` distinct 20–60 second highlights across the full transcript. The count is an integer from 1 to 3 and defaults to 1. Rank by score and include each title, reason and source times in metadata. Report the returned count and explain any shortfall. An MP4 without ranges uses the default 0.2 to 59.6 seconds.

Center-crop each interval to the requested params.ratio (default 9:16). The MP4 and JPEG share the same frame dimensions with the short edge set by params.render_height (default 1080, also 720, 480 or 360). Keep the source audio when present. Use the public video's original-language captions where available, with `params.subtitle_language` as an optional language preference. Use multilingual Faster-Whisper medium with automatic device selection and FP16 on CUDA when a usable caption source is unavailable. Keep silence free of invented captions.

Use `params.font_style` for the burned-in subtitles and cover typography. Supported styles are CLASSIC (default), HORMOZI and CINEMATIC. Each manual range can override the style with `font_style` and reuse a previous Qwen title via `title`. For automatic highlights, use the selected Qwen title on each cover.

`params.subtitle_mode` applies to every clip. Use `karaoke` (default) to highlight the active word when word timings exist, `plain` for static text, and `off` for an MP4 without burned-in captions. Return a clip-relative SRT in every mode when cues are available.

Apply the optional `params.watermark` text at its requested position on each MP4, using `watermark.opacity` as a percentage (1–100, default 70).

Use a fixed center crop by default, including gameplay. On 9:16 output, `params.face_tracking` enables a single following crop. When `params.dynamic_split` is true, follow a solo face full screen and stack two distinct faces top to bottom in group shots. This visual mode takes precedence when both options are enabled.

For an optional opening teaser, read `params.hook.start` and `params.hook.end` relative to each selected clip. Play that excerpt with its dialogue and captions, apply a brief visual glitch at the end, then play the full clip from its beginning. Mix music continuously across the cut.

With `params.hook_v2=true`, Qwen jointly chooses up to three distinct ideas from spoken excerpts of 3–6 seconds within each clip and orders them into a teaser. Insert four full-screen white frames after each excerpt, including before the main clip. Play a short rising sweep during each flash and resume dialogue and subtitles afterwards. Use the same playback timeline for framing, audio, subtitles and the SRT. Record the excerpts in playback order at `hook_v2.items` in the clip metadata. Keep only eligible moments, separated by at least one second in the source. Record the reason for a shortfall. If none qualify, start directly with the main clip. Hook V2 defaults to false and requires the full build.

Background music is off by default. For `params.bgm_mode` set to `background` or `ducking`, mix the packaged Alex Morgan track at 25% base volume. Ducking responds to the original soundtrack. Apply music after caption timing and highlight selection.

Place subtitles on the clip timeline. Deliver `clip.mp4`, `thumbnail.jpg` and, for an interval with captions, `clip.srt`. Append `_2` or `_3` before the extensions for additional intervals. Deliver `transcript.json` with source-clock cues and coverage, plus `metadata.json` with the ordered clips, their times and filenames. Report success after verifying the complete set.

When `params.silence_trim` is true, use Qwen to select retained source intervals for each main clip. Only internal audio pauses may be shortened. Deliver the SRT on the edited timeline and include the selected `keep_segments` in metadata. The default is false.
