set -eu
# CUDA runtime and cuBLAS are shared with CTranslate2 via install_render.sh.
llama=/opt/osc-llama
install -d "$llama"
archive=$(mktemp)
trap 'rm -f "$archive"' EXIT
release=https://github.com/ggml-org/llama.cpp/releases/download/b12921
curl -fLsS --retry 3 --retry-all-errors --max-time 420 \
  "$release/llama-b12921-bin-ubuntu-cuda-12.8-x64.tar.gz" -o "$archive"
echo "f69ab74eddfa6f62dc04dd84951116693074d87d4431958d9d1109fb7dd46f1a  $archive" | sha256sum -c -
tar -xzf "$archive" -C "$llama" --strip-components=1 --wildcards \
  'llama-b12921/llama-server' 'llama-b12921/*.so*'
test -f "$llama/libggml-cuda.so"
test -x "$llama/llama-server"
model=https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b
curl -fLsS --retry 3 --retry-all-errors --connect-timeout 20 --max-time 600 \
  "$model/Qwen3-4B-Q4_K_M.gguf?download=true" -o "$llama/Qwen3-4B-Q4_K_M.gguf"
echo "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5  $llama/Qwen3-4B-Q4_K_M.gguf" | sha256sum -c -
curl -fLsS --retry 3 "$model/LICENSE" -o "$llama/LICENSE-Qwen"
curl -fLsS --retry 3 https://raw.githubusercontent.com/ggml-org/llama.cpp/b12921/LICENSE -o "$llama/LICENSE-llama.cpp"
PYTHONPATH=/opt/osc-render-deps python3 -c 'from jsonschema import Draft202012Validator'
