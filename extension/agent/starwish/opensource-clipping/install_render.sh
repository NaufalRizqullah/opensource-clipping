set -eu
sha256sum --check contracts.sha256
sha256sum --check subtitle_core.sha256
sha256sum --check replay_core.sha256
sha256sum --check hook_core.sha256
sha256sum --check trim_core.sha256
sha256sum --check broll_core.sha256
sha256sum --check voiceover_core.sha256
sha256sum --check thumbnail_core.sha256
sha256sum --check framing_core.sha256
sha256sum --check watermark_core.sha256
sha256sum --check render_layout_core.sha256
sha256sum --check video_effects_core.sha256
sha256sum --check typography_core.sha256
sha256sum --check speaker_core.sha256
apt-get update
apt-get install -y --no-install-recommends ffmpeg fontconfig fonts-dejavu-core ca-certificates curl
# MediaPipe's Python vision API imports OpenCV on Linux.
apt-get install -y --no-install-recommends libgl1 libglib2.0-0
fonts=/usr/local/share/fonts/opensource-clipping
install -d "$fonts"
# Studio uses three distinct static Montserrat faces.
montserrat_url=https://raw.githubusercontent.com/JulietaUla/Montserrat/679ead9bcd0d6cef6d3712369dc49fe72e8bd8d7
curl -fsSL --retry 3 --max-time 90 "$montserrat_url/fonts/ttf/Montserrat-Regular.ttf" -o "$fonts/montserrat.ttf"
curl -fsSL --retry 3 --max-time 90 "$montserrat_url/fonts/ttf/Montserrat-Black.ttf" -o "$fonts/montserrat-black.ttf"
curl -fsSL --retry 3 --max-time 90 "$montserrat_url/fonts/ttf/Montserrat-Medium.ttf" -o "$fonts/montserrat-medium.ttf"
curl -fsSL --retry 3 --max-time 90 "$montserrat_url/OFL.txt" -o "$fonts/montserrat-LICENSE.txt"
for family in anton roboto bebas-neue inter lora; do
  weight=400
  if [ "$family" = lora ]; then weight=700; fi
  curl -fsSL --retry 3 --max-time 90 "https://cdn.jsdelivr.net/fontsource/fonts/$family@5.3.0/latin-$weight-normal.ttf" -o "$fonts/$family.ttf"
  curl -fsSL --retry 3 --max-time 90 "https://cdn.jsdelivr.net/npm/@fontsource/$family@5.3.0/LICENSE" -o "$fonts/$family-LICENSE.txt"
done
(cd "$fonts" && sha256sum -c -) <<'FONTS'
3e8abe50c44c82e2242e97d1ec8c0d385c4890cdc50447bcdb8605c81a38cfb2  montserrat.ttf
ea67b37f8776eebea135cd1fe9adeaf6f9427683e8dc11ab8398b6be5f102c60  montserrat-black.ttf
dae47428bb041f9716604e0e07b5b0c8585b3bdd8183362f75c69fe7bb3cfaf4  montserrat-medium.ttf
7c7c718a62e315a83fb5b5b0b086028bae10fc153701cf0f0b168e5f5a0c28f9  inter.ttf
d36126af8af99e6b74c0451bcc94c2e6c5df02abd16ea65d69004c9d0074d612  lora.ttf
56ff0da14df67cbdd38d47bd657c7bb65c3defe2af792472c895c21cb1c4e341  anton.ttf
9ee3f5a5051700f9bc671d383ce46ee9f238543c4ce0c2dc3d6c23b55cf0efe4  roboto.ttf
1551a5e5f8c3288fcb62dd7438525748e3e541d58683911392da95883bcbfa4e  bebas-neue.ttf
FONTS
fc-cache -f "$fonts"
# Family alone cannot distinguish the three Montserrat weights.
check_face() {
  selected=$(fc-match -f '%{postscriptname}' "$1")
  echo "Font match: $1 -> $selected"
  test "$selected" = "$2"
}
check_face 'Montserrat:style=Regular' Montserrat-Regular
check_face 'Montserrat Black' Montserrat-Black
check_face 'Montserrat Medium' Montserrat-Medium
check_face Inter Inter-Regular
check_face 'Lora:style=Bold' Lora-Bold
check_face Anton Anton-Regular
check_face Roboto Roboto-Regular
check_face 'Bebas Neue' BebasNeue-Regular
# Leave Debian's Python packages untouched. Use these pinned wheels for setup and rendering.
python3 -m pip install --no-cache-dir --only-binary=:all: --require-hashes --target /opt/osc-render-deps -r requirements-workspace.txt
export PYTHONPATH=/opt/osc-render-deps
python3 -c 'import packaging; assert packaging.__file__.startswith("/opt/osc-render-deps/"), packaging.__file__'
install -d /opt/osc-framing
face_model=/opt/osc-framing/blaze_face_short_range_v1.tflite
curl -fsSL --retry 3 --max-time 90 'https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite' -o "$face_model"
echo "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f  $face_model" | sha256sum --check -
# Exercise a real inference while building, including the native library and model.
python3 - "$face_model" <<'FACE'
import sys
import mediapipe as mp
import numpy as np

options = mp.tasks.vision.FaceDetectorOptions(base_options=mp.tasks.BaseOptions(model_asset_path=sys.argv[1]))
with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:
    detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((128, 128, 3), dtype=np.uint8)))
FACE
# Sortformer runs on the CPU runtime already required by Faster-Whisper.
python3 -c 'import onnxruntime as ort; assert "CPUExecutionProvider" in ort.get_available_providers()'
speaker_url=https://huggingface.co/ardaminsin/diar_streaming_sortformer_4spk-v2.1-onnx/resolve/a274d1d4033c58f9ba508a4189ecc79995a8d55d
for file in mel.onnx step.onnx LICENSE NOTICE; do
  curl -fsSL --retry 3 --max-time 360 "$speaker_url/$file" -o "/opt/osc-framing/$file"
done
curl -fsSL --retry 3 --max-time 90 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -o /opt/osc-framing/face_landmarker.task
(cd /opt/osc-framing && sha256sum -c -) <<'SPEAKERS'
a0c233da80fcc5b7ca8b10f852f9809754e1f97d96e23fe75448adddf0980b14  mel.onnx
e7240ce92b02cbd48063b7c15145cc1a44c7c7310b09950d303dba4245276d69  step.onnx
6247d0a0d0c93ace18120a55ae9353f7cd0b384ec9dd3c70fd00c69df7261c65  LICENSE
e487b20d2d9b1ff25ace55858ee1c847ebefb0fe393ea3229fc43c9e177f85f3  NOTICE
64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  face_landmarker.task
SPEAKERS
# Original Supertone ONNX graphs and four stock voices, including the model license.
voice_url=https://huggingface.co/Supertone/supertonic-3/resolve/3cadd1ee6394adea1bd021217a0e650ede09a323
install -d /opt/osc-voice/onnx /opt/osc-voice/voice_styles
while read -r digest file; do
  curl -fsSL --retry 3 --max-time 360 "$voice_url/$file" -o "/opt/osc-voice/$file"
  echo "$digest  /opt/osc-voice/$file" | sha256sum --check -
done < voiceover.sha256
model_url=https://huggingface.co/Systran/faster-whisper-medium/resolve/08e178d48790749d25932bbc082711ddcfdfbc4f
install -d /opt/whisper-medium
for file in config.json vocabulary.txt tokenizer.json model.bin; do
  curl --fail --silent --show-error --location --retry 3 --retry-all-errors --connect-timeout 20 --max-time 420 \
    "$model_url/$file?download=true" --output "/opt/whisper-medium/$file"
done
sha256sum --check - <<'SHA256'
3622a2ddc41ec0e0fd4e68c13c6830f03b90c38d89aaad184de02c8c642cf807  /opt/whisper-medium/config.json
34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913  /opt/whisper-medium/vocabulary.txt
fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab  /opt/whisper-medium/tokenizer.json
9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae  /opt/whisper-medium/model.bin
SHA256
lib=/usr/local/lib/opensource-clipping
install -d "$lib/clipping"
install -m 644 voiceover.py video_sources.py ai_settings.py clip_batch.py "$lib/"
install -m 644 subtitle_core.py hook_core.py trim_core.py broll_core.py voiceover_core.py "$lib/"
install -m 644 thumbnail_core.py framing_core.py watermark_core.py render_layout_core.py video_effects_core.py "$lib/"
install -m 644 typography_core.py speaker_core.py replay_core.py contracts.py agent_adapter.py "$lib/"
install -m 644 media_parts.py clip_ranges.py caption_timing.py caption_sources.py kinetic.py render.py framing.py dynamic_split.py speaker_focus.py studio_core.py watermark.py bgm.py video_effects.py video_quality.py silence_trim.py hook_v2.py broll_placement.py reuse.py social_metadata.py workspace_job.py "$lib/"
touch "$lib/clipping/__init__.py"
project_url=https://raw.githubusercontent.com/NaufalRizqullah/opensource-clipping/ef8567dc4a0e03f31e940dc8159d097f9064e188/clipping
install -d "$lib/clipping/studio" "$lib/assets/bgm"
# The two workspace builds share one immutable revision and checksum list.
if [ "${1:-manual}" = full ]; then
  install -d "$lib/clipping/providers"
  touch "$lib/clipping/providers/__init__.py"
fi
tr -d '\r' < clipping_core.sha256 > "$lib/clipping_core.sha256"
while read -r digest module; do
  case "$module" in
    config.py|studio/*.py) ;;
    metadata.py|providers/*.py) [ "${1:-manual}" = full ] || continue ;;
    *) echo "Unexpected clipping module: $module" >&2; exit 1 ;;
  esac
  curl -fsSL --retry 3 --max-time 60 "$project_url/$module" -o "$lib/clipping/$module"
  echo "$digest  $lib/clipping/$module" | sha256sum --check -
done < "$lib/clipping_core.sha256"
# Both the installer and the renderer use this pinned Studio track list.
tr -d '\r' < bgm_tracks.sha256 > "$lib/bgm_tracks.sha256"
while read -r digest track; do
  install -d "$lib/assets/bgm/${track%/*}"
  curl -fsSL --retry 3 --max-time 120 "${project_url%/clipping}/assets/bgm/$track" -o "$lib/assets/bgm/$track"
  echo "$digest  $lib/assets/bgm/$track" | sha256sum --check -
done < "$lib/bgm_tracks.sha256"

python3 -m pip install --no-cache-dir --only-binary=:all: --require-hashes --target /opt/osc-render-cuda -r requirements-cuda.txt
ln -s /opt/osc-render-cuda/nvidia /opt/osc-nvidia
