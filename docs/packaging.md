# Memakai OpenSource Clipping dari aplikasi Python

Versi pengembangan lokal saat ini `1.18.0.dev1` dengan skema request dan hasil `1`. [Sumber versi](../clipping/contracts.py) dipakai oleh metadata wheel, banner CLI dan `ClipResult.core_version`. Wheel ini belum dipublikasikan. Perintah di bawah memakai Python 3.12. Metadata paket mendukung Python ≥3.10, sedangkan ketersediaan wheel dependensi media bergantung pada sistem dan versi Python.

## Bangun sekali, pasang di aplikasi tujuan

Dari root checkout dengan `uv` dan backend build tersedia, jalankan perintah berikut. Opsi `--offline` memakai cache lokal.

```sh
uv build --offline --wheel --out-dir .cache/stage5-dist
```

Salin berkas `.whl` ke direktori aplikasi tujuan atau gunakan path absolutnya. Di virtual environment aplikasi tersebut, pilih profil yang sesuai. Contoh pemasangan berikut mengasumsikan berkas berada di direktori aktif. Pip memerlukan sumber dependensi yang tersedia, misalnya direktori wheel lokal.

```sh
python -m pip install "./opensource_clipping-1.18.0.dev1-py3-none-any.whl[runtime]"
clipping --help
```

Untuk pemasangan tanpa jaringan, gunakan `--no-index --find-links ./wheelhouse` dengan semua wheel dependensi profil yang dipilih. Cache uv terpisah dari cache pip. Jangan menambahkan checkout ke `PYTHONPATH` ketika memeriksa instalasi.

| Profil | Cakupan |
| --- | --- |
| Wheel dasar | Kontrak Python, orkestrasi dan bantuan CLI. Dependensi langsungnya `python-dotenv`. Import `clipping` hanya memerlukan pustaka standar. |
| `[render]` | OpenCV, MediaPipe, NumPy, Pillow, requests dan yt-dlp. Dipakai tes render CPU dengan transkripsi dan analisis tiruan. |
| `[runtime]` | Profil render ditambah pengunduhan, Faster Whisper, SDK Gemini dan klien untuk NVIDIA serta vLLM. Pilih ini untuk memproses video otomatis. |
| `[runtime,litellm]`, `[runtime,yolo]`, `[runtime,diarization]`, `[runtime,voiceover]` | Tambahkan fitur sesuai kebutuhan. Pilih build Torch dan torchaudio yang serasi dengan CPU atau CUDA sebelum memasang fitur yang memerlukannya. |

[Konfigurasi distribusi](../pyproject.toml) membatasi isi paket pada `main.py`, modul Python langsung di `clipping/`, `clipping/providers/` dan `clipping/studio/`, termasuk `studio.py` yang memuat renderer berdasarkan nama file. Wheel memuat metadata dan [lisensi MIT](../LICENSE). Aplikasi web, notebook, skrip repo, extension, token, model dan koleksi media berada di luar wheel.

## Contoh pemanggil

Contoh ini untuk instalasi `[runtime]`. Siapkan MP4 tepercaya, FFmpeg dan FFprobe di PATH, serta `GOOGLE_API_KEY` di lingkungan proses. Pemrosesan asli dapat mengunduh model dan aset serta memakai kuota Gemini. Untuk verifikasi offline gunakan tes di bawah.

```python
from pathlib import Path
from uuid import uuid4
from clipping import ClipRequest, ClippingEngine, ExecutionContext

request = ClipRequest(
    source=str(Path("input.mp4").resolve()), source_platform="local",
    max_clips=1, use_auto_bgm=False, use_broll=False,
)
context = ExecutionContext(
    job_id=uuid4().hex, work_dir="jobs",
    whisper_device="cpu", whisper_compute_type="int8",
)
result = ClippingEngine().run(request, context=context)
for clip in result.clips:
    print(clip.rank, clip.artifacts["video"])
```

Gunakan satu job aktif per proses. Simpan sumber di luar folder job. Manifest dan klip berada di `jobs/<job_id>/outputs/`. Tangani `ClipError` serta status `partial` dan `cancelled` sesuai [kontrak Python](plans/opensource-clipping-development-plan.md#4-kontrak-publik-python-v1). Jangan memasukkan kunci API ke `ClipRequest`.

## Dependensi aplikasi dan aset

- [requirements.txt](../requirements.txt) mempertahankan instalasi checkout untuk CLI, Web Studio dan uploader, termasuk SDK autentikasi dan unggah Google. Mesin memakai `google-genai` untuk Gemini. SDK YouTube tidak termasuk dependensi langsung wheel. Gunakan [panduan extension](../extension/README.md) untuk integrasi dan migrasi jalur lama.
- [requirements-test.txt](../requirements/requirements-test.txt) berisi pytest, pustaka pengujian API, YAML dan Pillow. Pengujian paket memakai uv dengan cache build terpisah. Profil Kaggle tetap mengikuti [constraints aplikasi](../requirements/constraints-kaggle.txt).
- Sediakan FFmpeg dengan H.264 (`libx264` untuk CPU), AAC dan filter subtitle libass bila diperlukan. FFprobe membaca informasi media. Untuk GPU gunakan driver dan pustaka yang sesuai dengan encoder serta Faster Whisper. Tes paket hanya memeriksa CPU.
- Untuk musik otomatis, sediakan MP3 milik sendiri di `assets/bgm/<mood>/` relatif terhadap direktori kerja saat konfigurasi dimuat. Folder kosong membuat render berlanjut tanpa musik. Lihat [daftar mood](../assets/bgm/README.md). Siapkan font, model wajah dan cache Whisper sebelum menjalankan pemrosesan tanpa jaringan. Periksa izin penggunaan setiap aset dan lisensi dependensi secara terpisah dari lisensi kode.

## Verifikasi offline

Jalankan dari root checkout. Tes kontrak memakai komponen tiruan. Tes paket membuat virtual environment kosong di luar checkout, memasang wheel dengan uv offline, menjalankan CLI dan pemanggil Python terisolasi, serta memeriksa isi paket dan dependensi. Untuk profil render, sediakan FFmpeg, FFprobe dan cache uv sesuai [constraints tes CPU](../requirements/constraints-wheel-test.txt). Gunakan Python 3.12 untuk profil tes yang dipatok ini.

```powershell
$env:UV_OFFLINE = "1"
$env:UV_PYTHON_DOWNLOADS = "never"
$env:PYTHON_DOTENV_DISABLED = "1"
$env:OSC_TEST_RENDER = "1"
python -m pytest -q -m "not local_llm" tests/test_installed_package.py tests/test_clipping_contracts.py tests/test_clipping_service.py tests/test_channel_equivalence.py
```

Tanpa `OSC_TEST_RENDER=1` tes media dilewati. Dengan opsi tersebut, tes membuat video sintetis, mengganti transkripsi, analisis, deteksi wajah dan pengambilan font, lalu menjalankan renderer asli dan memeriksa MP4 serta thumbnail. Tidak ada inferensi lokal atau akun platform. [Workflow CI](../.github/workflows/package.yml) menyiapkan cache sebelum fase tes offline.

## Upgrade dan pemulihan

1. Simpan wheel dan daftar dependensi versi yang sedang dipakai. Bangun versi baru dengan nomor pengembangan baru dan uji di virtual environment terpisah.
2. Cocokkan versi paket dan versi skema. Versi ini menerima `schema_version=1`. Uji fixture request lama dan pembacaan manifest sebelum memindahkan worker.
3. Setelah job aktif selesai, ganti lingkungan worker. Pulihkan lingkungan dan wheel sebelumnya jika verifikasi gagal. Pertahankan folder job, database dan kredensial di luar instalasi paket.

Pembuatan wheel dan validasi lokal tidak mengunggah paket ke registry.
