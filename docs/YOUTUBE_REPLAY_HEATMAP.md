# YouTube replay heatmap

[← README](../README.md) · **English** · [Bahasa Indonesia](YOUTUBE_REPLAY_HEATMAP_ID.md)

When you download a YouTube video, OpenSource Clipping uses the replay heatmap by default if one is available. It sends the AI up to eight time ranges that viewers replayed most often, alongside the transcript. Ranges labeled **Most replayed** get priority.

Each score compares replay activity within the same video. The AI uses the surrounding dialogue to decide where each clip starts and ends. It can also select highlights outside those ranges.

Replay hints work in every layout with either YouTube captions or a Whisper transcript. Using `--no-subs` turns off subtitles in the output and leaves replay hints enabled.

If the heatmap is missing or invalid, the AI uses the transcript alone. The same applies to local MP4s, videos passed with `--reuse-source-video`, and downloads from other platforms. Loading cached AI results skips clip selection entirely.

---

## Turn off replay hints

To select highlights from the transcript alone, add `--no-replay-heatmap` to your CLI command.

```bash
python main.py --url "https://www.youtube.com/watch?v=xn62VNS-IsM" --no-replay-heatmap
```

| Interface | Setting |
|---|---|
| Web Studio | Turn off **YouTube replay heatmap** when creating a job. |
| Notebook | Set `USE_REPLAY_HEATMAP = False`. |
| Python API | Pass `use_replay_heatmap=False` to `ClipRequest`. |
