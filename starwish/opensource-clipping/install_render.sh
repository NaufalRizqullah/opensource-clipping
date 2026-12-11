set -eu
apt-get update
apt-get install -y --no-install-recommends ffmpeg fontconfig fonts-dejavu-core ca-certificates curl
# MediaPipe's Python vision API imports OpenCV on Linux.
apt-get install -y --no-install-recommends libgl1 libglib2.0-0
fonts=/usr/local/share/fonts/opensource-clipping
install -d "$fonts"
# libass requests the family "Montserrat". Use the upstream static Regular face.
montserrat_url=https://raw.githubusercontent.com/JulietaUla/Montserrat/679ead9bcd0d6cef6d3712369dc49fe72e8bd8d7
curl -fsSL --retry 3 --max-time 90 "$montserrat_url/fonts/ttf/Montserrat-Regular.ttf" -o "$fonts/montserrat.ttf"
curl -fsSL --retry 3 --max-time 90 "$montserrat_url/OFL.txt" -o "$fonts/montserrat-LICENSE.txt"
for family in anton roboto bebas-neue; do
  curl -fsSL --retry 3 --max-time 90 "https://cdn.jsdelivr.net/fontsource/fonts/$family@5.3.0/latin-400-normal.ttf" -o "$fonts/$family.ttf"
  curl -fsSL --retry 3 --max-time 90 "https://cdn.jsdelivr.net/npm/@fontsource/$family@5.3.0/LICENSE" -o "$fonts/$family-LICENSE.txt"
done
(cd "$fonts" && sha256sum -c -) <<'FONTS'
3e8abe50c44c82e2242e97d1ec8c0d385c4890cdc50447bcdb8605c81a38cfb2  montserrat.ttf
56ff0da14df67cbdd38d47bd657c7bb65c3defe2af792472c895c21cb1c4e341  anton.ttf
9ee3f5a5051700f9bc671d383ce46ee9f238543c4ce0c2dc3d6c23b55cf0efe4  roboto.ttf
1551a5e5f8c3288fcb62dd7438525748e3e541d58683911392da95883bcbfa4e  bebas-neue.ttf
FONTS
fc-cache -f "$fonts"
for family in Montserrat Anton Roboto 'Bebas Neue'; do
  selected=$(fc-match -f '%{family[0]}' "$family:style=Regular")
  echo "Font match: $family -> $selected"
  test "$selected" = "$family"
done
python3 -m pip install --no-cache-dir --only-binary=:all: 'faster-whisper==1.2.1' 'ctranslate2==4.6.3' 'huggingface-hub>=0.21,<1'
python3 -m pip install --no-cache-dir --only-binary=:all: 'mediapipe==0.10.32' 'opencv-contrib-python==4.11.0.86'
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
install -m 644 media_parts.py clip_ranges.py caption_timing.py caption_sources.py render.py framing.py dynamic_split.py visual_layout.py watermark.py bgm.py silence_trim.py hook_v2.py broll_placement.py workspace_job.py "$lib/"
touch "$lib/clipping/__init__.py"
project_url=https://raw.githubusercontent.com/NaufalRizqullah/opensource-clipping/5235b34327fb459310770e9a800b9247d843bd20/clipping
curl -fsSL --retry 3 --max-time 60 "$project_url/config.py" -o "$lib/clipping/config.py"
echo "719185f932c61d7c1fa07ea7f155cc5ae1a934babad958f297a023537dbbc330  $lib/clipping/config.py" | sha256sum --check -
track=alex-morgan-background-music-545525.mp3
install -d "$lib/clipping/studio" "$lib/assets/bgm/chill"
curl -fsSL --retry 3 --max-time 60 "$project_url/studio/audio_bgm.py" -o "$lib/clipping/studio/audio_bgm.py"
curl -fsSL --retry 3 --max-time 120 "${project_url%/clipping}/assets/bgm/chill/$track" -o "$lib/assets/bgm/chill/$track"
(cd "$lib" && sha256sum -c -) <<'BGM'
b7245893fcc640323d3ecfa45d383360128177a590d90b9c72f771b6c93794a4  clipping/studio/audio_bgm.py
4eb9fcfd68823b73a1fff5bf599025258bfd5a59acc57e536aa359f47739b4b1  assets/bgm/chill/alex-morgan-background-music-545525.mp3
BGM

python3 -m pip install --no-cache-dir --only-binary=:all: --no-deps --target /opt/osc-render-cuda \
  'nvidia-cublas-cu12==12.8.4.1' 'nvidia-cudnn-cu12==9.10.2.21' \
  'nvidia-cuda-runtime-cu12==12.8.90' 'nvidia-cuda-nvrtc-cu12==12.8.93'
ln -s /opt/osc-render-cuda/nvidia /opt/osc-nvidia
