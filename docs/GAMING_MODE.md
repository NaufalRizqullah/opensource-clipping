# Gaming Mode

[← README](../README.md#gaming-mode) · **English** · [Bahasa Indonesia](GAMING_MODE_ID.md) · [CLI options](#cli-options) · [Kaggle notebook](../notebooks/opensource-clipping-gaming.ipynb)

**Gaming Split** turns a recording with an embedded webcam into a vertical 9:16 clip. The webcam goes on top. Centered gameplay fills the rest. Start with **1:1** to keep more of the game in view. Try **3:4** when the action is small and stays near the center.

**[Try the interactive crop preview](https://naufalrizqullah.github.io/opensource-clipping/studio/gaming-crop.html?lang=en&sample=ishowspeed)** or open [the local preview](studio/gaming-crop.html) in a browser. Switch between the iShowSpeed and MiawAug samples, change the split or draw a webcam box on your own recording. The samples use saved detections. Your video stays on your device.

1. Pick **iShowSpeed** and switch **Game crop** between **1:1** and **3:4**. Watch the blue outline and the boat in the preview.
2. Turn off **Match the panel height to the webcam** and drag the slider to **50%**. Toggle **Use the detected coordinates as a manual crop** to compare blurred margins with a tighter webcam crop.
3. Select **MiawAug** to try a webcam on the other side. Click **Copy options** and paste the result after `python main.py --url "VIDEO_URL" --clips 1`. The first reliable webcam detection locks the rectangle for the rest of this video in the current run. Until then, each missed highlight uses the centered 9:16 crop and the next highlight tries again. Debug views keep sampling faces for the yellow boxes while the locked crop stays fixed. For edited footage with moving overlays, check the preview or choose a manual rectangle.

## Quick start

From the project root, replace `VIDEO_URL` with the recording's URL. This requests one highlight with automatic webcam detection **and** automatic height.

```bash
python main.py --url "VIDEO_URL" --clips 1 --layout gaming-split --auto-facecam-height
```

Three settings work independently. Percentages in this guide always list **webcam first, gameplay second**.

| What you control | CLI default | What to change |
|---|---|---|
| Webcam location | `--facecam-roi auto` | Detect a stable face on the left or right, or enter a rectangle in source pixels. |
| Panel heights | `--top-ratio 0.35` → 35/65 | Use `--auto-facecam-height` to match the webcam shape, or choose a fixed share such as `0.50`. |
| Gameplay framing | `--game-crop 1:1` | Choose `3:4` for a narrower starting crop. Keep the output at `--ratio 9:16`. |

## What 1:1 and 3:4 show

**1:1 fills the lower panel, but it does not preserve the full 16:9 source.** The renderer first takes the largest centered rectangle with the chosen ratio. Then it trims that rectangle again to match the space left below the webcam. The picture keeps its proportions.

![The dashed yellow square and portrait rectangle show the first crop on iShowSpeed's recording. Blue shows what survives the second crop at 35/65.](assets/gaming/crop-en.webp)

This [iShowSpeed clip](https://www.youtube.com/watch?v=kR8bhkVAgBY) starts at **1920×1080**. With a **1080×1920** output and **35/65** split, the webcam gets 672 pixels and gameplay gets 1248. Both options fill the same 1080×1248 panel.

| Game crop | First crop in the source | Visible source pixels | What changes |
|---|---|---|---|
| `1:1` | 1080×1080 | **935×1080** | Trims 145 pixels across the two sides. The full source height and more water around the boat remain visible. |
| `3:4` | 810×1080 | **810×936** | Trims 72 pixels from both the top and bottom. The boat looks larger and less of its wake fits. |

The minimap at the far left disappears in both versions. Crop settings cannot bring back a HUD outside the selected area. The source webcam is part of the same video, so a webcam that overlaps the gameplay crop can appear twice.

**Why can the two options look identical?** At **25/75** the bottom panel is 1080×1440, exactly 3:4. On this source, the square is trimmed to the same centered 810×1080 area as the 3:4 crop. At 35/65 or 50/50 the difference becomes visible again.

## Automatic height

The app measures the webcam once per highlight. It scales the selected width to the canvas width, rounds the corresponding height to the nearest even pixel and gives the remaining height to gameplay. Changing only `--game-crop` leaves the webcam untouched.

### MiawAug at the bottom right

![MiawAug's detector view on the left and automatic 1:1 and 3:4 clips on the right. Both use a 38.6% webcam panel.](../assets/images/gaming-split-en.png)

In [MiawAug's recording](https://www.youtube.com/watch?v=dfw0pub48eo), MediaPipe located a **621×427** webcam area at **(1299, 653)**. At 1080 pixels wide, the top panel needs **742 pixels**. Gameplay gets **1178 pixels**, a **38.6/61.4** split. The overlay has a transparent background, so its rectangular crop includes some of the game behind the streamer.

- **Auto 1:1** keeps 990×1080 source pixels. More of the cash register and its display stay visible.
- **Auto 3:4** keeps 810×884. The banknotes look larger, but the upper part of the display and the right edge are cut off.

```bash
python main.py --url "VIDEO_URL" --clips 1 --layout gaming-split --auto-facecam-height --game-crop 3:4
```

### iShowSpeed on the left

![Automatic 1:1 and 3:4 clips alongside two 50/50 versions. The detected webcam has blurred margins while the manually selected webcam is cropped.](assets/gaming/facecam-en.webp)

The **388×241** webcam at **(0, 461)** produces **670 pixels** of webcam and **1250 pixels** of gameplay, or **34.9/65.1**. In the first two examples the webcam fits without padding. The game uses **933×1080** pixels for 1:1 and **810×938** for 3:4.

The last two clips both use **50/50 and 1:1**. They show how the webcam selection changes the result.

| Webcam setting | What happens in the 960-pixel top panel |
|---|---|
| Detected area, fixed height | The entire 388×241 webcam stays visible. A blurred background fills the space above and below. |
| Manual area, fixed height | The center 271×241 pixels fill the panel. The streamer appears larger and the sides of the room disappear. |

To keep a manually selected webcam intact without blurred margins, combine `--facecam-roi` with `--auto-facecam-height`. If the calculated height leaves no room for gameplay, the renderer uses the manual share.

## Manual examples

For a fixed split, omit `--auto-facecam-height`. Keep `--facecam-roi auto` if you only want to change the height. This example keeps the full detected webcam and gives each panel half the screen.

```bash
python main.py --url "VIDEO_URL" --clips 1 --layout gaming-split --top-ratio 0.50 --game-crop 1:1
```

To control the webcam area too, open the [crop preview](studio/gaming-crop.html) locally and select a video at the same resolution as the download. Drag around the webcam and copy `x:y:width:height`. The origin is the top-left corner. The example below uses iShowSpeed's **1920×1080** source. Measure again if the source resolution or webcam position changes.

```bash
python main.py --url "VIDEO_URL" --clips 1 --layout gaming-split --source-height 1080 --facecam-roi 0:461:388:241 --top-ratio 0.35 --game-crop 1:1
```

![Four manual iShowSpeed renders. Each pair compares 1:1 and 3:4 with a fixed 35/65 or 50/50 split.](assets/gaming/manual-en.webp)

Use the same webcam coordinates and change the last two options. The numbers under the pictures are **source pixels retained for gameplay**, before resizing.

| Split | Options | Output heights in pixels | Visible gameplay |
|---|---|---|---|
| 35/65 | `--top-ratio 0.35 --game-crop 1:1` | 672 / 1248 | 935×1080 |
| 35/65 | `--top-ratio 0.35 --game-crop 3:4` | 672 / 1248 | 810×936 |
| 50/50 | `--top-ratio 0.50 --game-crop 1:1` | 960 / 960 | 1080×960 |
| 50/50 | `--top-ratio 0.50 --game-crop 3:4` | 960 / 960 | 810×720 |

A shorter gameplay panel can show **more of the sides and less of the top and bottom**. Compare the 1:1 versions. At 50/50 the renderer uses the full width of the initial square and trims its height.

## Subtitles

![Rendered sample captions on the 35/65, automatic and 50/50 boundaries alongside a clip without captions and a standard 9:16 clip.](assets/gaming/subtitles-en.webp)

Subtitles are on by default. The text is centered across the boundary between the webcam and gameplay. On a 1080×1920 clip, the center is 672 pixels from the top at 35/65, 742 pixels in the automatic MiawAug example, and 960 pixels at 50/50. A standard 9:16 clip or a fallback without a webcam keeps the usual lower position.

Add `--no-subs` to render without subtitles, set `USE_SUBTITLES = False` in Kaggle or use `subtitles=False` in `ClipRequest`. Highlight selection can still use a transcript. The Dev Mode examples below use `--no-subs` so the crops are easy to see. Omit it to include captions on the vertical output.

In the interactive preview, uncheck **Subtitles (sample text)** to hide the example and include `--no-subs` in the copied options.

## Dev Mode

Start with a side-by-side preview to check the framing. The [MiawAug example](#miawaug-at-the-bottom-right) shows the detector view on the left.

```bash
python main.py --url "VIDEO_URL" --clips 1 --layout gaming-split --auto-facecam-height --no-hook --no-broll --no-bgm --no-subs --dev-mode-with-output-merge
```

- **Yellow** marks candidate faces in the nearest sampled frame. The time shown is the sample's position in the source. A manual webcam skips detection.
- **Green** outlines the webcam pixels used in the clip. **Blue** outlines the final gameplay area. The footer reports both percentages. The preview tool uses a dashed yellow outline for the initial game crop.
- If no stable face wins, the renderer uses a **centered 9:16 crop** with 0% webcam. Set `--facecam-roi` for a centered camera, competing faces or an unreliable overlay.
- The selected crops stay fixed through trims and hooks from the same recording. B-roll covers only gameplay.

### Advanced example

With the `yolo` extra installed, this command uses YOLO, automatic height and 3:4 gameplay. It saves the vertical clip and debug view separately with the original audio.

```bash
python main.py --url "VIDEO_URL" --clips 1 --layout gaming-split --ratio 9:16 \
  --source-height 1080 --render-height 1080 \
  --face-detector yolo --yolo-size 8m --facecam-roi auto \
  --auto-facecam-height --game-crop 3:4 --dev-mode-with-output \
  --no-hook --no-broll --no-bgm --no-subs
```

## CLI options

| Argument | Default | Description |
|---|---|---|
| `--url` | Required | One video URL or a space-separated list. Manual coordinates apply to every video in the batch. |
| `--clips` | `7` | Number of highlights to request per video. Use `1` to check the framing first. |
| `--layout` | `standard` | Select `gaming-split` to put the webcam above the game. |
| `--ratio` | `9:16` | Required canvas shape for Gaming Split. Use `--game-crop` to change the gameplay framing. |
| `--facecam-roi` | `auto` | Detect a stable webcam on the left or right. Supply `x:y:width:height` in source pixels to skip detection. |
| `--auto-facecam-height` | Off | Match the top panel to the webcam's aspect ratio per clip. Works with either a detected or a manual area. |
| `--top-ratio` | `0.35` | Manual webcam share, strictly between 0 and 1. Use `0.35` for 35/65 or `0.50` for 50/50. Turn off automatic height to use it. |
| `--game-crop` | `1:1` | Start with a wider square or a narrower `3:4` crop. The renderer trims the center again to fill the lower panel without stretching. |
| `--face-detector` | `mediapipe` | Use MediaPipe on CPU or install the `yolo` extra and choose `yolo` for GPU support. Only used with automatic detection. |
| `--yolo-size` | `8m` | YOLO model variant. Choose `8n`, `8s`, `8m`, `8n_v2` or `9c`. |
| `--source-height` | `max` | Download up to this height. Check the actual resolution before entering manual coordinates. |
| `--cleanup-source` | Off | Delete the downloaded video, source captions and temporary audio once all selected clips have been saved, before downloading the next video. |
| `--render-height` | `1080` | Produces 1080×1920 in 9:16. Use `source` to set the short side from the source height. |
| `--no-hook`, `--no-broll`, `--no-bgm`, `--no-subs` | Off | Skip the teaser, B-roll, background music or subtitles. Each flag works independently. |
| `--dev-mode` | Off | Render the annotated source only as `*_dev_mode_ready.mp4` (1920×1080). |
| `--dev-mode-with-output` | Off | Save a clean vertical clip and a separate `*_dev_mode_ready.mp4` preview. |
| `--dev-mode-with-output-merge` | Off | Save one `*_dev_mode_merge_ready.mp4` with the preview and output side by side (2648×1220). |

Choose at most one dev flag. Gaming Split cannot be combined with `--split-screen`, `--dynamic-split` or `--camera-switch`. Run `python main.py --help` for shared audio, subtitle and export settings.

## Kaggle, Studio and Python

- **Kaggle** — open the [Gaming Split notebook](../notebooks/opensource-clipping-gaming.ipynb). Keep one URL and set `CLIPS_PER_VIDEO = 1` for a quick test. The defaults use MediaPipe, automatic webcam height and `CHUNK_TRANSCRIPT = "auto"`. Configure Kaggle Secrets in section 2. Enable `RETRY_FAILED_BATCH` only when the previous batch manifest and videos are still available.
  The notebook enables `CLEANUP_SOURCE = True` by default. Failed, partial and empty renders keep their source files. Retry mode also keeps reused files. Set `CLEANUP_SOURCE = False` to keep every download.
  Set `GAME_CROP` to `"1:1"` or `"3:4"`. With `AUTO_FACECAM_HEIGHT = False`, `TOP_RATIO = 0.35` means 35/65 and `0.50` means 50/50. Choose `DEV_MODE = "off"`, `"preview"`, `"both"` or `"merge"`.
- **Web Studio** — choose **Aspect Ratio → 9:16 · Gaming Split**. In **Managed Studio**, choose **9:16 → Layout → Gaming Split**. Leave the webcam area blank for detection. Choose automatic height or enter a percentage such as `50`.
- **Python** — pass `layout="gaming-split"`, `facecam_roi="auto"`, `auto_facecam_height=True` and `game_crop="1:1"` to `ClipRequest`. Set `auto_facecam_height=False` to apply `top_ratio`.
