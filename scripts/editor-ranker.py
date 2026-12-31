"""Download a pinned multilingual sentence encoder at image build time only."""
import hashlib
import pathlib
import shutil
import urllib.request

base = ("https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/"
        "resolve/e8f8c211226b894fcb81acc59f3b34ba3efd5f42/")
root = pathlib.Path("/opt/ranker")
root.mkdir()
for name, expected in [
    ("tokenizer.json", "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8"),
    ("onnx/model_quint8_avx2.onnx", "98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f"),
]:
    target = root / name.split("/")[-1]
    with urllib.request.urlopen(base + name, timeout=180) as src, target.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    with target.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise RuntimeError(f"Checksum mismatch: {name}")
