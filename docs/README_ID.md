<br />
<div align="center">
  <a href="https://github.com/NaufalRizqullah/opensource-clipping">
    <img src="../assets/images/opensource-clipping-logo-editable.svg" alt="Logo" width="350">
  </a>

  <h3 align="center">OpenSource Clipping</h3>

  <p align="center">
    <strong>Ultimate AI Auto-Clipper & Teaser Generator</strong><br>
    Proyek open-source yang mengubah video panjang menjadi highlight pendek bergaya sinematik, lengkap dengan hook teaser, subtitle karaoke, dan thumbnail otomatis.
    <br />
    <a href="../README.md">🇬🇧 Read in English</a>
    &middot;
    <a href="https://github.com/NaufalRizqullah/opensource-clipping/issues/new">Laporkan Bug</a>
    &middot;
    <a href="https://github.com/NaufalRizqullah/opensource-clipping/issues/new">Minta Fitur Baru</a>
  </p>

  <p align="center">
    <a href="https://www.star-history.com/naufalrizqullah/opensource-clipping">
    <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/badge?repo=NaufalRizqullah/opensource-clipping&type=rank&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/badge?repo=NaufalRizqullah/opensource-clipping&type=rank" />
    <img alt="Star History Rank" src="https://api.star-history.com/badge?repo=NaufalRizqullah/opensource-clipping&type=rank" />
    </picture>
    </a>
  </p>
</div>

---

## 🤝 Sponsor

Terima kasih khusus kepada para sponsor kami yang telah mendukung Projek ini.

  <h3>🌟 Sponsor Unggulan: Mozhenzhen</h3>

  <a href="https://mozhenzhen.com/go/opensource-clipping">
    <img src="../assets/sponsors/opensource-clippingxMozhenzhen.png" alt="OpenSource Clipping × Mozhenzhen">
  </a>

🐼 **Pilihan Partner: Jangan bayar kemahalan untuk AI! API kemahalan? Model palsu? Takut ketipu? Cek [Mozhenzhen](https://mozhenzhen.com/go/opensource-clipping) sebelum beli:**
- 🏷️ **Capek bayar token kemahalan? [Cek Harga]** 2.000+ model · 350K+ listing. Bandingkan langganan resmi, API relay, dan tarif pay-as-you-go secara berdampingan.
- 🛡️ **Khawatir soal model palsu atau di-nerf? [Verifikasi]** 5.000+ API relay · 100K laporan verifikasi. Cek ulasan developer asli dan audit keaslian model.
- 🧭 **Cari akun atau top-up yang tepercaya? [Direktori Akun & Top-Up]** 1.200+ penjual · 20K+ produk (akun, top-up, team seat) dengan harga transparan di awal, kecepatan pengiriman, dan ketentuan garansi.
- 🎁 **Cari kredit API gratis? [Benefit Gratis]** Free tier, promo, dan hub relay komunitas yang diperbarui setiap hari dan bisa diklaim kapan saja.
- ⭐ **Selalu Gratis · Mozhenzhen tidak menjual layanan AI — peringkat murni berbasis data** 👉 Cek sekarang: [mozhenzhen.com](https://mozhenzhen.com/go/opensource-clipping)

---

## Starwish

Agen eksperimental `opensource-clipping` menerima satu MP4 atau tautan publik YouTube, Google Drive, TikTok, atau Instagram. Qwen memilih satu highlight secara bawaan. Anda bisa meminta hingga 30 klip otomatis atau menentukan sendiri 1–3 rentang waktu.

[Panduan penggunaan dan contoh permintaan](../extension/agent/starwish/USAGE.md) · [Referensi teknis agen](../extension/agent/starwish/README.md) · [Kontrak adapter dan uji offline](../extension/agent/starwish/ADAPTER.md)

## ✨ Fitur Utama

| Fitur | Deskripsi |
|---|---|
| **[Mode Gaming](#mode-gaming)** | Tampilkan webcam di atas gameplay. Atur persentase layar atau ikuti rasio webcam secara otomatis. |
| **AI Transcriber** | Transkripsi per-kata dengan akurasi tinggi menggunakan **Faster-Whisper** (medium multibahasa) |
| **AI Content Curator** | Menganalisis transkrip video, memilih momen highlight, dan membuat metadata menggunakan Google Gemini, NVIDIA NIM, vLLM self-hosted, atau LiteLLM. |
| **Smart Auto-Framing** | Pelacakan wajah via **[MediaPipe BlazeFace (Short-Range)](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector)** dengan algoritma Smooth Pan, Deadzone & anti-jitter |
| **Cinematic Teaser Hook** | Hook 3 detik dengan overlay gelap, cinematic bars, dan transisi **TV Glitch** |
| **Karaoke Subtitles** | Subtitle `.ASS` yang menyala per-kata (gaya Alex Hormozi / Veed) |
| **Kinetic Typography** | Penekanan kata otomatis dengan animasi bounce/stagger & sistem dual-font |
| **B-Roll Integration** | Mengambil stock footage kontekstual dari **Pexels** dengan crossfade & Ken Burns (Mendukung Hybrid, Split-Screen & Camera-Switch) |
| **Multi-Hook Intro (V2)** | Membuat intro dengan 3-4 potongan hook cepat yang disertai transisi white flash/glitch |
| **Smart Segment Trimming** | AI dinamis memotong bagian kosong/membosankan di tengah video untuk pacing cepat |
| **Auto-BGM & Ducking** | Musik latar otomatis dari koleksi lokal (`assets/bgm/`) dengan 2 mode: *sidechain ducking* (volume BGM otomatis turun saat bicara) atau *background* (volume konstan). File MP3 di-loop otomatis jika lebih pendek dari video |
| **Auto-Thumbnail** | Judul di tengah menyesuaikan font dan ukuran gambar. Frame diambil pada detik ke-5 atau titik tengah bagian utama setelah pemotongan, mana yang lebih awal. |
| **Watermark Engine** | Watermark teks & gambar kustom dengan posisi yang dapat diatur (9 posisi), padding, opacity, dan ukuran dinamis |
| **Metadata Lintas Platform** | Judul/deskripsi/tag YouTube + caption TikTok — semua dalam Bahasa Inggris |
| **Auto YouTube Uploader** | Upload klip highlight beserta metadata ke YouTube secara otomatis dengan penjadwalan (opsional) |
| **Auto Facebook Reels Uploader** | Upload Reels ke Facebook Pages via Meta Graph API dengan penjadwalan otomatis — klip pertama langsung publish, klip berikutnya dijadwalkan otomatis dengan interval yang bisa dikonfigurasi (opsional) |
| **Podcast Split-Screen** | Diarization speaker otomatis via **Pyannote** dengan layout split-screen atas-bawah untuk podcast (9:16). Mendukung **3+ speaker lintas scene** dengan frozen frame fallback per-speaker |
| **Podcast Camera Switch** | Deteksi speaker aktif otomatis dengan switching yang scene-aware — crop full 9:16 fokus ke pembicara aktif; blurred pillarbox hanya saat speaker di scene yang sama bicara bersamaan (9:16) |
| **AI Voice-Over** | Menambahkan narasi pembuka dengan **edge-tts**, gambar diam, gelombang suara, dan cahaya tepi. Dialog klip diputar setelah pembuka. |

## 📋 Prasyarat

**Setup vLLM Kaggle eksperimental:** [notebook Gemma 4 Q4](../notebooks/kaggle-vllm-gemma4.ipynb) dan [panduan](KAGGLE_VLLM.md) menyiapkan server terpisah untuk satu GPU 16 GB yang didukung. Log T4 yang diberikan mengonfirmasi satu evaluasi transkrip pendek berhasil setelah workaround attention; validasi video/Studio lengkap masih menunggu. P100 tidak didukung preset ini. Provider default tetap Gemini.

- **Python** 3.10+
- **FFmpeg** terinstall dan tersedia di PATH
- **GPU CUDA** disarankan (untuk Whisper; bisa fallback ke CPU)
- **Provider AI**: [API key Gemini](https://aistudio.google.com/apikey), key NVIDIA NIM, atau server vLLM yang berjalan ([konfigurasi](providers.md))
- **Pexels API Key** (opsional, untuk B-roll — [dapatkan di sini](https://www.pexels.com/api/))
- **HuggingFace Token** (opsional, untuk split-screen / camera-switch — [dapatkan di sini](https://huggingface.co/settings/tokens), perlu accept [Pyannote model agreement](https://huggingface.co/pyannote/speaker-diarization-3.1))

## ☁️ Menjalankan di Google Colab (Direkomendasikan)

Jika Anda tidak memiliki GPU di laptop/PC, cara termudah untuk menjalankan pipeline ini adalah melalui **Google Colab**.
Buka notebook Google Colab baru, pastikan Runtime memakai **T4 GPU**, lalu jalankan cell berikut secara berurutan:

**Cell 1: Setup & Clone**
```python
!rm -rf ./* ./.*
!git clone https://github.com/your-username/opensource-clipping.git .
!pip install -r requirements.txt
```

**Cell 2: Setup API Keys**
```python
import os
from pathlib import Path
from google.colab import userdata

# Daftarkan GOOGLE_API_KEY di menu Secrets Colab (ikon kunci)
GOOGLE_API_KEY = userdata.get("GOOGLE_API_KEY")

env_text = f"GOOGLE_API_KEY={GOOGLE_API_KEY}\n"
Path(".env").write_text(env_text, encoding="utf-8")
```

**Cell 3: Eksekusi (Contoh termasuk fallback Kaggle untuk float32)**
```python
URL_YOUTUBE = "https://www.youtube.com/watch?v=Dc4_aBFAYWE&pp=0gcJCdkKAYcqIYzv"
JUMLAH_CLIP = 10
RASIO = "9:16"
FONT_STYLE = "DEFAULT"
GEMINI_MODEL = "gemini-3-flash-preview"
# Gunakan 'float32' untuk limitasi hardware Kaggle, atau 'float16' untuk standar Colab T4
WHISPER_COMPUTE_TYPE = "float32"

!python main.py \
  --url "{URL_YOUTUBE}" \
  --clips {JUMLAH_CLIP} \
  --ratio "{RASIO}" \
  --font-style "{FONT_STYLE}" \
  --hook-duration 3 \
  --words-per-sub 5 \
  --gemini-model "{GEMINI_MODEL}" \
  --whisper-compute-type "{WHISPER_COMPUTE_TYPE}" \
  --no-bgm
```

> 💡 **Baru pertama kali?** Gunakan **[Quick Start Notebook](../notebooks/Quick_Start.ipynb)** — notebook yang ramah pemula dengan konfigurasi minimal, instruksi langkah demi langkah dalam Bahasa Inggris, dan hanya 3 pengaturan yang perlu diubah (URL YouTube, jumlah klip, dan model Whisper).
>
> Kami juga menyertakan `notebooks/Lib_OpenSource_Clipping.ipynb` sebagai template lengkap.

Kedua notebook menyediakan sel **YouTube Cookies Setup** opsional. Setelah setup proyek, unggah ekspor `cookies.txt` berformat Netscape dan isi `YOUTUBE_COOKIES_FILE` dengan path filenya, misalnya `/content/cookies.txt` di Colab atau file dalam Input privat Kaggle. Nilai awal dibaca dari environment variable `OSC_YOUTUBE_COOKIES_FILE`; nilai kosong mempertahankan deteksi otomatis `youtube_cookies.txt`. Path yang diisi diprioritaskan dan harus menunjuk ke file yang tersedia. Jalankan ulang sel cookie setelah mengganti path. Simpan file cookie secara privat.

Keduanya juga menyediakan pilihan **Gemini atau vLLM**. Sebelum instalasi dependency, isi `AI_PROVIDER = "vllm"` dan konfigurasi endpoint/model server aktif, atau gunakan `START_LOCAL_VLLM = True` untuk menyiapkan environment aplikasi/server Python 3.12 terpisah serta menjalankan pemeriksaan GPU, startup, dan evaluasi singkat. Gemini tetap menjadi pilihan bawaan; vLLM tidak memerlukan `GOOGLE_API_KEY`. Server lokal memakai Whisper CPU/int8 dan dilengkapi sel Stop. Lihat [setup provider notebook](providers.md#quick-start-and-lib-notebooks).

---

## 🎬 Web Studio (GitHub Pages + Remote GPU)

**Clipping Studio** adalah dashboard berbasis browser yang di-hosting gratis di **GitHub Pages** dan terhubung ke notebook Kaggle/Colab sebagai backend — memberikan GUI lengkap untuk mengontrol pipeline AI clipping tanpa setup lokal.

**🔗 Buka Studio:** [naufalrizqullah.github.io/opensource-clipping/studio/](https://naufalrizqullah.github.io/opensource-clipping/studio/)

**🎥 Video Panduan:**

[![Tonton panduan penggunaan di YouTube](https://img.youtube.com/vi/L_N8zEJhm6M/maxresdefault.jpg)](https://www.youtube.com/watch?v=L_N8zEJhm6M)

### Cara Kerja

```
┌─────────────────────┐     HTTPS (ngrok)     ┌──────────────────────────┐
│   GitHub Pages      │ ◄──────────────────►   │   Kaggle / Colab         │
│   (Frontend Statis) │                        │   (FastAPI + GPU)        │
│                     │   POST /api/jobs       │                          │
│   studio/index.html │ ────────────────────►  │   web/api/app.py         │
│   studio/new-job    │   GET  /api/jobs/:id   │   pipeline clipping      │
│   studio/settings   │ ◄────────────────────  │   Whisper + Gemini       │
└─────────────────────┘                        └──────────────────────────┘
        GRATIS                                         GRATIS (GPU)
```

**Bahasa antarmuka:** Studio menggunakan **Inggris (EN)** secara default. Pilih **ID · Bahasa Indonesia** pada menu **Language** di sidebar (buka menu pada ponsel) untuk langsung beralih bahasa. Pilihan diingat saat berpindah halaman atau memuat ulang Studio tanpa menghapus isian formulir. Pengaturan ini mengubah bahasa antarmuka; konten video dan log backend tetap menggunakan bahasa aslinya. Lihat [panduan terjemahan Studio](STUDIO_I18N.md) untuk kontributor.

### Cara Pakai

1. **Jalankan backend** — Buka versi terbaru [`notebooks/kaggle-studio-server.ipynb`](../notebooks/kaggle-studio-server.ipynb) di Kaggle (atau Colab), aktifkan Internet dan GPU, tambahkan API key ke Secrets, lalu jalankan cell berurutan. **Prepare Python 3.12** menyiapkan interpreter terpisah sehingga kernel notebook Python 3.13 tetap dapat dipakai tanpa diganti. Notebook menyimpan environment di luar Output secara default. Pilih profil Torch CPU bila ingin memperkecil instalasi Studio. Biarkan `START_LOCAL_VLLM=False` untuk Gemini/NVIDIA, atau aktifkan untuk menyiapkan Gemma 4 Q4 dalam environment server terpisah beserta evaluasi singkatnya. **Public URL** baru muncul setelah pemeriksaan kesiapan backend berhasil. Lihat [panduan setup dan troubleshooting](KAGGLE_STUDIO.md).

2. **Buka Studio** — Kunjungi [halaman Studio](https://naufalrizqullah.github.io/opensource-clipping/studio/) di browser.

3. **Connect** — Klik tombol **Connect** di sidebar, paste URL tunnel, lalu klik **Test & Connect**.

4. **Buat job** — Masuk ke **New Job**, masukkan URL YouTube, atur konfigurasi clip, dan klik **Start Clipping**. Pantau progress secara real-time dari Dashboard.

> **Catatan:** URL tunnel berubah setiap kali notebook di-restart. Studio menyimpan URL terakhir di `localStorage` untuk kemudahan, namun perlu diupdate setelah setiap sesi baru.

---

## Memakai mesin clipping di aplikasi lain

[Studio terkelola](managed-studio.md) tersedia di `/studio/` pada server terkelola. Masuk dengan kunci akses dari pengelola, pilih video, atur klip, lalu pantau progres dan unduh hasil melalui riwayat pribadi. Halaman ini menampilkan kuota harian yang diperiksa server.

Operator dapat mengaktifkan [sandbox kredit](managed-billing.md) untuk menguji saldo per akun, pemisahan akses marketplace dan estimasi biaya tiap job. Fitur ini nonaktif secara default dan tidak memproses pembayaran asli.

[Panduan operasi](managed-operations.md) menjelaskan cara menelusuri job, mengukur waktu dan memori, memeriksa cadangan serta memulihkan hasil ke direktori baru. Jika versi core berbeda dengan antrean, worker menolak mulai agar job tetap bisa dijalankan dengan versi asal.

Untuk integrasi HTTP, jalankan [backend terkelola v1](managed-api.md) di proses terpisah. Aplikasi dapat mengirim MP4 atau URL langsung yang diizinkan, menerima ID job, memantau progres, membatalkan dan mengunduh hasil milik pengguna. Satu worker memakai mesin Python yang sama dengan antrean SQLite pada satu mesin. Studio lama tetap memakai `/api/jobs`.

Bangun wheel dengan `uv build --wheel`, lalu pasang dengan profil `runtime` di lingkungan aplikasi tujuan. Impor `ClipRequest`, `ExecutionContext`, dan `ClippingEngine` dari `clipping`. Lihat [panduan paket](packaging.md) untuk contoh, kebutuhan FFmpeg, lokasi aset, serta tes offline. Web Studio dan extension tetap tersedia di repository.

## 🚀 Cara Cepat (Lokal)

Dependency dasar tetap di `requirements.txt` pada root proyek. Profil khusus dan constraints dikumpulkan di [requirements/](../requirements/README.md).

```bash
# 1. Clone repo
git clone https://github.com/your-username/opensource-clipping.git
cd opensource-clipping

# 2. Install dependensi (pilih salah satu)
pip install -r requirements.txt          # pip / Colab
# uv sync --extra runtime               # dependensi pemrosesan CLI dan Python

# 3. Setup API key
cp .env.sample .env
# Edit file .env dan masukkan GOOGLE_API_KEY kamu

# 4. Jalankan (Wajib sertakan --url)
python main.py --url "https://youtube.com/watch?v=VIDEO_ID"
# 5. Contoh Eksekusi

# Mode Standar (Default untuk 5 klip)
python main.py --url "https://youtube.com/watch?v=VIDEO_ID" --clips 5 --ratio 16:9

# Menggunakan YouTube Cookies (Untuk menghindari 403 Forbidden / bot detection)
python main.py --url "https://youtube.com/watch?v=VIDEO_ID" --yt-cookies chrome
# atau menggunakan file ekspor cookies.txt
python main.py --url "https://youtube.com/watch?v=VIDEO_ID" --yt-cookies youtube_cookies.txt

# Batch Processing (Multi-URL) & Cleanup Source
# Memproses banyak video sekaligus dan otomatis menghapus video asli setelah dirender
python main.py --url "https://youtube.com/watch?v=ID1" "https://youtube.com/watch?v=ID2" --clips 3 --ratio 9:16 --cleanup-source

# Prioritaskan kualitas source tertinggi yang tersedia (default)
python main.py --url "https://youtube.com/watch?v=VIDEO_ID" --source-height max

# Batasi kualitas source hingga 1440p (2K)
python main.py --url "https://youtube.com/watch?v=VIDEO_ID" --source-height 1440

# Tuning output lebih tajam (mode biasa maupun dynamic-split)
python main.py --url "https://youtube.com/watch?v=VIDEO_ID" \
  --source-height 2160 \
  --video-cq 19 \
  --video-crf 17 \
  --video-preset slow \
  --video-scale-algo lanczos

# Mode Advanced (YOLOv8 GPU Face Tracking & Font Khusus)
python main.py --url "https://youtube.com/watch?v=VIDEO_ID" \
  --clips 7 \
  --face-detector yolo \
  --yolo-size 8m \
  --font-style STORYTELLER

# Mode Podcast Split-Screen (2 speaker, 9:16)
python main.py --url "https://youtube.com/watch?v=PODCAST_ID" \
  --clips 3 \
  --ratio "9:16" \
  --split-screen

# Mode Podcast Camera Switch (auto-switch ke speaker aktif, blurred pillarbox saat overlap)
python main.py --url "https://youtube.com/watch?v=PODCAST_ID" \
  --clips 3 \
  --ratio "9:16" \
  --camera-switch \
  --switch-hold-duration 2.0 \
  --switch-blend-duration 0.0

# Mode Multi-Speaker Podcast (3 speaker lintas 2 scene)
python main.py --url "https://youtube.com/watch?v=PODCAST_ID" \
  --clips 3 \
  --ratio "9:16" \
  --camera-switch \
  --diarization-speakers 3

# Custom Hook Manual (menggunakan klip .mp4 eksternal)
python main.py --url "URL_VIDEO" --hook-source "URL_DRIVE_ATAU_PATH" --hook-source-start 5.0 --hook-duration 4

# Rendering Ultra-HD 2K (Download 1440p dan render resolusi vertikal 1440p native dengan penajaman)
python main.py --url "URL_VIDEO" --source-height 1440 --render-height source --video-sharpen

# Menggunakan NVIDIA NIM (DeepSeek-V3) sebagai pengganti Gemini
python main.py --url "URL_VIDEO" --ai-provider nvidia --nvidia-model "deepseek-ai/deepseek-v3"

# vLLM milik sendiri (server sudah berjalan; Kaggle satu GPU memakai Whisper CPU)
python main.py --url "URL_VIDEO" --ai-provider vllm --clips 1 --whisper-device cpu --whisper-compute-type int8

# Output kotak untuk Instagram Feed (1:1)
python main.py --url "URL_VIDEO" --ratio "1:1" --clips 5

# Output portrait Instagram/Facebook (4:5)
python main.py --url "URL_VIDEO" --ratio "4:5" --clips 5

# Output portrait klasik (3:4)
python main.py --url "URL_VIDEO" --ratio "3:4" --clips 5

# TikTok source
python main.py --url "https://www.tiktok.com/@username/video/1234567890" --source tiktok --clips 3

# Instagram source
python main.py --url "https://www.instagram.com/reel/123456789/" --source instagram --clips 3

# Google Drive source
python main.py --url "https://drive.google.com/file/d/1234567890/view" --source gdrive --clips 3
```

### Menggunakan LiteLLM (Provider AI Opsional)

LiteLLM memungkinkan penggunaan berbagai model AI dari
OpenAI, Anthropic, Google Vertex AI, OpenRouter, serta
model lokal melalui inference server seperti Ollama.

Instal dependensi opsional dari direktori utama proyek:

```bash
pip install -r requirements/litellm.txt
```

**Contoh 1: OpenAI**

Tambahkan konfigurasi berikut pada file `.env`:

```env
AI_PROVIDER=litellm
LITELLM_MODEL=openai/gpt-4o
OPENAI_API_KEY=your_openai_api_key
```

Jalankan proses clipping:

```bash
python main.py --url "URL_VIDEO" --ai-provider litellm --litellm-model "openai/gpt-4o" --clips 5
```

**Contoh 2: Model lokal dengan Ollama (Eksperimental)**

Instal Ollama dan unduh model:

```bash
ollama pull qwen2.5:7b
```

Pastikan server Ollama sudah berjalan, kemudian
tambahkan konfigurasi berikut pada file `.env`:

```env
AI_PROVIDER=litellm
LITELLM_MODEL=ollama_chat/qwen2.5:7b
OLLAMA_API_BASE=http://localhost:11434
```

Jalankan proses clipping:

```bash
python main.py --url "URL_VIDEO" --ai-provider litellm --litellm-model "ollama_chat/qwen2.5:7b" --clips 5
```

Model lokal tidak memerlukan API cloud berbayar, tetapi
membutuhkan kapasitas RAM, VRAM, dan context length
yang memadai.

> LiteLLM bersifat opsional. Gemini tetap menjadi
> provider AI default.
> Jaga kerahasiaan API key dan jangan commit file `.env`.

Lihat [Konfigurasi AI Provider](providers.md) dan
[Dokumentasi LiteLLM](https://docs.litellm.ai/)
untuk informasi lebih lanjut.


## ⚙️ Opsi CLI

```
python main.py --help
```

| Argumen | Default | Deskripsi |
|---|---|---|
| `--url`, `-u` | — | URL video yang akan diproses (Wajib) |
| `--yt-cookies` | `None` | Cookies dari browser (misal `chrome`) atau path ke `cookies.txt` untuk menghindari pemblokiran yt-dlp |
| `--source` | `youtube` | Sumber video. Pilihan: `youtube`, `tiktok`, `instagram`, `gdrive`. |
| `--clips`, `-n` | `7` | Jumlah klip highlight yang dihasilkan |
| `--ratio`, `-r` | `9:16` | Rasio aspek output (`9:16`, `16:9`, `1:1`, `3:4`, `4:5`) |
| `--source-height` | `max` | Batas tinggi resolusi source saat download (`max`, `1080`, `1440`, `2160`, dst.) |
| `--ai-provider` | `gemini` | Provider analisis (`gemini`, `nvidia`, `vllm`, atau `litellm`). Lihat [konfigurasi provider](providers.md). |
| `--litellm-model` | `LITELLM_MODEL` | Nama model LiteLLM beserta prefix provider (misal `openai/gpt-4o`). |
| `--nvidia-model` | `deepseek...` | Nama model untuk NVIDIA NIM API (misal `deepseek-ai/deepseek-v3`). |
| `--render-height` | `1080` | Panjang sisi pendek hasil render dalam piksel (`1080`, `1440`, `2160`, atau `source` untuk memakai tinggi video sumber) |
| `--video-bitrate` | `auto` | Target bitrate video (misal 8M, 12M, auto). 'auto' menyesuaikan resolusi. |
| `--video-sharpen` | — | Aktifkan filter penajaman (sharpening) ringan untuk hasil lebih jernih. |
| `--video-cq` | `23` | Target kualitas CQ untuk NVENC (lebih kecil = lebih tajam). [Range: 15-20 (Sangat Tajam), 21-25 (Standar), 26-50 (Buram)] |
| `--video-crf` | `20` | Target kualitas CRF untuk libx264 (lebih kecil = lebih tajam). [Range: 15-20 (Sangat Tajam), 21-25 (Standar), 26-50 (Buram)] |
| `--video-preset` | `auto` | Override preset encoder (NVENC: `p1`-`p7`, x264: `ultrafast`-`veryslow`). Gunakan `auto` untuk default. |
| `--video-scale-algo` | `lanczos` | Algoritma resize render (`lanczos`: tajam, `bicubic`: seimbang, `area`/`bilinear`: cepat/buram) |
| `--words-per-sub` | `5` | Maks kata per grup subtitle karaoke |
| `--hook-duration` | `3` | Durasi hook teaser (detik) |
| `--font-style` | `HORMOZI` | Preset font (`DEFAULT`, `STORYTELLER`, `HORMOZI`, `CINEMATIC`) |
| `--no-broll` | — | Nonaktifkan footage B-roll |
| `--no-hook` | — | Nonaktifkan hook glitch teaser |
| `--hook-source` | `None` | URL Google Drive atau path lokal untuk file video custom hook tunggal (.mp4) |
| `--hook-source-start` | `0.0` | Waktu mulai (detik) di dalam video custom hook |
| `--no-bgm` | — | Nonaktifkan musik latar |
| `--bgm-mode` | `ducking` | Mode mixing BGM: `ducking` (sidechain compress — volume BGM otomatis turun saat bicara) atau `background` (volume konstan rendah) |
| `--edge-glow` | `False` | Terapkan efek ambient edge glow ke seluruh output video (hook, klip, broll, voiceover). Secara default, glow hanya muncul pada intro voice-over. |
| `--edge-glow-mode` | `smooth` | Strategi render edge glow: `default` (original 10s loop, bisa patah di titik loop), `smooth` (10s loop dengan auto-adjusted speed agar seamless), `full` (render full durasi tanpa loop, lebih berat tapi anti-patah). |
| `--watermark` | `False` | Aktifkan watermark pada klip hasil render |
| `--text` | `None` | Teks watermark (contoh: 'Nama Channel') |
| `--image` | `None` | Path ke file gambar watermark (PNG dengan alpha direkomendasikan, juga mendukung JPG, JPEG, WEBP) |
| `--opacity` | `70` | Transparansi watermark (1-100%) |
| `--position` | `center-right`| Posisi watermark (9 pilihan: `top-left`, `center-right`, dll.) |
| `--padding` | `0` | Jarak watermark dari sisi layar dalam pixel |
| `--watermark-font-size` | `0` | Ukuran font teks watermark (0 = otomatis ~3% tinggi frame) |
| `--watermark-scale` | `15` | Tinggi gambar watermark dalam % tinggi frame (1-100) |
| `--no-subs` | — | Nonaktifkan semua rendering subtitle |
| `--no-karaoke` | — | Gunakan teks biasa tanpa highlight karaoke |
| `--advanced-text` | `False` | Aktifkan typografi kinetik (skala kata & animasi pop) |
| `--advanced-text-hook` | `False` | Aktifkan typografi kinetik khusus untuk hook teaser |
| `--use-dlp-subs` | — | Unduh dan gunakan subtitle bawaan YouTube untuk mempercepat proses (melewati Whisper) |
| `--face-detector` | `mediapipe` | Model AI untuk crop wajah (`mediapipe` atau `yolo`) |
| `--box-face-detection` | `False` | Tampilkan kotak kuning deteksi wajah (debug) |
| `--dev-mode` | `False` | **[Eksperimental]** Aktifkan visualisasi konteks 16:9 untuk proses tracking/stabilisasi 9:16 |
| `--dev-mode-with-output` | `False` | **[Eksperimental]** Menghasilkan video final dan video "Director's Console" secara bersamaan di file terpisah. |
| `--dev-mode-with-output-merge` | `False` | **[Eksperimental]** Menghasilkan satu video side-by-side (2648x1220) dengan bingkai kotak (boxed) dan legend (v0.9.3). |
| `--track-lines` | `False` | Tampilkan garis crosshair kuning dari kotak wajah ke batas window tracking |
| `--static-crop` | `False` | Nonaktifkan pelacakan wajah dan gunakan static center crop untuk format `1:1`, `3:4`, dan `4:5` |
| `--yolo-size` | `8m` | Parameter model YOLO ADetailer (`8n`, `8s`, `8m`, `8n_v2`, `9c`) |
| `--whisper-model` | `medium` | Ukuran model Whisper ([lihat daftar model](https://github.com/SYSTRAN/faster-whisper?tab=readme-ov-file#whisper)) |
| `--whisper-device` | `auto` | Device Whisper (`cuda`, `cpu`, `auto`) |
| `--whisper-compute-type` | `float16` | Whisper memakai FP16 di CUDA dan INT8 di CPU. Anda juga bisa memilih `float32` atau `int8`. |
| `--gemini-model` | `gemini-3-flash-preview` | Nama model Gemini |
| `--gemini-fallback-model` | `gemini-2.5-flash` | Nama model fallback Gemini jika model utama gagal |
| `--load-gemini-json` | `False` | Memuat file `gemini_response.json` dari folder output untuk melewati pemanggilan API Gemini AI (berguna untuk reproduksi/debug) |
| `--layout` | `standard` | Pilih `gaming-split` untuk [Mode Gaming](#mode-gaming) dengan rasio 9:16 |
| `--facecam-roi` | `auto` | Deteksi webcam di sisi kiri atau kanan, atau masukkan `x:y:lebar:tinggi` dalam piksel sumber |
| `--top-ratio` | `0.35` | Porsi tinggi layar untuk webcam, lebih dari 0 dan kurang dari 1. Sisanya untuk gameplay. |
| `--auto-facecam-height` | Nonaktif | Sesuaikan tinggi panel dengan rasio webcam tiap klip. Persentase manual tetap tersimpan. |
| `--game-crop` | `1:1` | Crop tengah gameplay ke `1:1` atau `3:4` sebelum menyesuaikan dengan panel bawah |
| `--split-screen` | `False` | Aktifkan mode split-screen untuk podcast (hanya 9:16, butuh `HF_TOKEN`). Mendukung 3+ speaker lintas scene |
| `--diarization-speakers` | `auto` | Jumlah speaker untuk diarization (set ke `3` untuk fix 3 orang, atau `auto` untuk deteksi visual AI otomatis) |
| `--camera-switch` | `False` | Potong ke speaker yang sedang aktif secara dinamis (Hanya 9:16). Butuh Token HF |
| `--switch-hold-duration` | `2.0` | Durasi minimum (detik) sebelum berpindah speaker (hanya untuk camera-switch) |
| `--switch-blend-duration` | `0.0` | Durasi transisi saat berganti speaker (0 = instant snap, 0.2 = smooth blend) |
| `--split-zoom` | `1.0` | Faktor zoom manual untuk panel split-screen (misal 1.2, 1.5) |
| `--split-v-align` | `0.5` | Perataan vertikal untuk panel split-screen (0.0=atas, 0.5=tengah, 1.0=bawah) |
| `--split-auto-zoom` | `False` | **[Baru]** Aktifkan zoom otomatis untuk memisahkan speaker agar frame tetap bersih dan fokus |
| `--split-max-zoom` | `2.5` | Batas zoom maksimal yang diperbolehkan untuk auto-zoom (default: 2.5) |
| `--track-step` | `None` | Frekuensi pengecekan wajah dalam detik (default: `0.25`) |
| `--track-deadzone` | `None` | Rasio area "aman" di mana kamera tidak bergerak (default: `0.15`) |
| `--track-smooth` | `None` | Faktor kecepatan kamera mengejar wajah (default: `0.30`) |
| `--track-jitter` | `None` | Ambang batas pixel untuk anti-getar (default: `5`) |
| `--track-snap` | `None` | Ambang batas lompatan wajah untuk hard cut (default: `0.25`) |
| `--track-conf` | `0.55` | **[Eksperimental]** Ambang batas keyakinan deteksi wajah (Naikkan untuk cegah hantu) |
| `--track-smooth-window` | `12` | **[Eksperimental]** Jumlah frame untuk stabilitas layout (12 frame ≈ 0.5 dtk) |
| `--scene-cut-threshold` | `18` | **[Eksperimental]** Sensitivitas deteksi cut kamera (Reset history instan) |
| `--track-iou-threshold` | `0.2` | **[Eksperimental]** Ambang batas penggabungan kotak wajah yang nempel |

## 📐 Rasio Aspek

OpenSource Clipping mendukung **5 rasio aspek output**. Semua rasio vertikal/kotak menyertakan **face-tracking** secara default untuk menjaga subjek tetap di tengah frame.

| Rasio | Resolusi Output | Face Tracking | Cocok Untuk |
|---|---|---|---|
| `9:16` | 1080×1920 | ✅ Ya | TikTok, Reels, YouTube Shorts |
| `16:9` | 1920×1080 | ❌ Tidak (letterbox jika source berbeda) | YouTube, Konten Landscape |
| `1:1` | 1080×1080 | ✅ Ya (bisa dinonaktifkan via `--static-crop`) | Instagram Feed, Twitter/X |
| `3:4` | 1080×1440 | ✅ Ya (bisa dinonaktifkan via `--static-crop`) | Instagram Portrait, Pinterest |
| `4:5` | 1080×1350 | ✅ Ya (bisa dinonaktifkan via `--static-crop`) | Instagram/Facebook Feed |

> [!NOTE]
> Jika menggunakan output `16:9` dengan source yang bukan 16:9 (misal video vertikal), sistem akan menerapkan **letterboxing** (bar hitam) untuk menjaga proporsi asli tanpa men-stretch gambar.

## Mode Gaming

**Gaming Split** mengubah rekaman yang sudah memuat webcam menjadi klip vertikal 9:16. Webcam tampil di atas dan potongan tengah gameplay mengisi sisa layar. Anda bisa mengatur area webcam, tinggi panel, dan crop gameplay secara terpisah.

### Deteksi webcam dan tinggi otomatis

Di Web Studio, pilih **Rasio Aspek → 9:16 · Gaming Split**. Di Managed Studio, pilih **9:16 → Tata letak → Gaming Split**. Kosongkan kolom area facecam, lalu pilih **Tinggi facecam → Otomatis · Ikuti rasio webcam**. Gunakan **Crop game 1:1** untuk tampilan lebih luas.

Untuk membuat satu klip dengan audio asli tanpa tambahan teks atau efek, ganti `URL_VIDEO` dengan tautan video Anda. Jalankan perintah ini dari folder utama proyek.

```bash
python main.py --url "URL_VIDEO" --clips 1 --source-height 1080 --render-height 1080 --ratio 9:16 --layout gaming-split --facecam-roi auto --auto-facecam-height --game-crop 1:1 --no-broll --no-hook --no-bgm --no-subs
```

`--source-height 1080` meminta video hingga 1080p. Resolusi yang tersedia bisa lebih rendah. Untuk rasio 9:16, `--render-height 1080` menghasilkan klip **1080×1920**.

### Pengaturan panel

| Pengaturan | Bawaan Gaming Split | Cara mengubah |
|---|---|---|
| Area webcam | Deteksi otomatis | Gunakan `--facecam-roi auto` atau masukkan `x:y:lebar:tinggi` dalam piksel video sumber. |
| Tinggi panel | Manual, 35% webcam dan 65% gameplay | Aktifkan `--auto-facecam-height` agar webcam tampil utuh tanpa tepi buram. Pilih **Manual** lagi di Studio untuk memakai persentase sebelumnya. |
| Persentase manual | `--top-ratio 0.35` | Isi `50` di Studio atau gunakan `--top-ratio 0.5` untuk pembagian 50/50. Hilangkan `--auto-facecam-height` agar nilai ini berlaku. |
| Crop gameplay | `--game-crop 1:1` | Pilih `3:4` untuk tampilan lebih sempit. Renderer menyesuaikan crop tengah agar memenuhi panel. Makin tinggi panel gameplay, makin banyak bagian samping yang bisa terpotong. |

Contohnya, webcam **440×376** diperbesar hingga lebarnya 1080 piksel. Setelah pembulatan ke bilangan genap terdekat, tinggi panel menjadi **922 piksel**. Gameplay mendapat sisa **998 piksel**. Pada pembagian manual 35/65, tinggi kedua panel menjadi 672 dan 1248 piksel. Dalam mode manual, webcam hasil deteksi bisa memiliki tepi buram. Jika Anda memilih area webcam sendiri, renderer memangkasnya agar memenuhi panel.

### Crop manual dan pemecahan masalah

Buka [pratinjau crop lokal](studio/gaming-crop.html) dan pilih video dengan resolusi yang sama seperti sumber render. Seret kotak di sekeliling webcam, lalu salin koordinatnya. Contoh ini memilih webcam 400×240 mulai dari titik (24, 480) dan memberinya 40% tinggi layar.

```bash
python main.py --url "URL_VIDEO" --source-height 1080 --ratio 9:16 --layout gaming-split --facecam-roi 24:480:400:240 --top-ratio 0.40 --game-crop 3:4 --no-broll
```

- MediaPipe mencari wajah yang posisinya stabil di sisi kiri atau kanan. Untuk memakai YOLO, pasang paket tambahan `yolo` dan gunakan `--face-detector yolo`. Area webcam tetap sama selama satu klip, termasuk pada potongan dan hook dari sumber yang sama.
- Jika deteksi gagal atau ada dua kandidat yang sama kuat, hasilnya berupa crop tengah 9:16. Gunakan koordinat manual untuk webcam di tengah, kamera grup, atau latar transparan. Tinggi otomatis tetap bisa digunakan. Jika area webcam tidak menyisakan ruang untuk gameplay, renderer memakai persentase manual.
- Nonaktifkan mode split podcast, perpindahan kamera, dan mode pratinjau Director. Jika B-roll aktif, hanya panel gameplay yang tertutup.

Untuk Python, gunakan `layout="gaming-split"`, `facecam_roi="auto"`, `auto_facecam_height=True`, dan `game_crop="1:1"` pada `ClipRequest`. Atur `auto_facecam_height=False` untuk memakai `top_ratio`.

## 🎙️ Perbedaan Mode Podcast

Saat memproses video podcast, Anda dapat memilih antara beberapa mode rendering cerdas. Mode-mode ini mendukung **3+ speaker di berbagai scene**.

### 1. **`--split-screen` (Layout Terpisah)**
Membagi layar menjadi beberapa panel untuk menampilkan pembicara sekaligus.
*   **Default:** Layout **Top-Bottom** permanen (mendukung 3+ speaker via pergantian panel).
*   **`--dynamic-split`:** Otomatis berganti antara **Full 9:16** (saat 1 orang bicara/terlihat) dan **Split** (saat 2+ orang aktif).
*   **Mode Pemicu (`--split-trigger`):**
    *   **`diarization` (Default):** Menggunakan audio (siapa yang bicara). Butuh `HF_TOKEN`. Ada efek redup pada speaker pasif.
    *   **`face`:** Menggunakan deteksi wajah visual. **Tanpa token**. Tidak ada efek redup.
*   **Fitur Optimasi:**
    *   **Smart Separation Zoom (`--split-auto-zoom`):** Menyesuaikan tingkat zoom panel secara dinamis untuk menjaga komposisi tetap padat pada pembicara dan membuang wajah orang lain yang ikut terdeteksi di panel yang sama. Sangat efektif jika pembicara duduk berdekatan.
    *   **Vertical Tracking:** Secara otomatis mengikuti ketinggian wajah target sehingga pembicara selalu berada di tengah secara vertikal (bisa diatur manual via `--split-v-align`).
*   **Cocok Untuk:** Podcast edukasi atau saat reaksi lawan bicara sangat penting.

### 2. **`--camera-switch` (Switching Sinematik)**
Meniru gaya editing profesional dengan fokus penuh pada satu pembicara yang aktif.
*   **Tampilan:** **Full 9:16** yang berpindah-pindah.
*   **Scene-Aware:** Otomatis memakai **Blurred Pillarbox** jika dua orang di scene yang sama bicara bersamaan; tetap full crop jika dari scene berbeda.
*   **Cocok Untuk:** Storytelling, interview, atau klip dengan energi tinggi.

---

### **Tabel Perbandingan**

| Fitur | `--split-screen` | `--camera-switch` |
| :--- | :--- | :--- |
| **Layout Visual** | Split (Atas-Bawah) | Layar Penuh (Switching) |
| **Mode Dinamis** | ✅ `--dynamic-split` (Otomatis) | ✅ Selalu Dinamis |
| **Sumber Pemicu** | Audio atau Visual (`--split-trigger`) | Audio Saja (Diarization) |
| **Reaksi Lawan Bicara** | ✅ Keduanya terlihat | ❌ Hanya 1 yang terlihat |
| **Prasyarat** | Opsional `HF_TOKEN` (Mode visual tanpa token) | `HF_TOKEN` (Wajib) |

> [!TIP]
> Gunakan `--split-screen --dynamic-split --split-trigger face` untuk proses render tercepat tanpa perlu API token khusus atau model Diarization.

---

## 🚀 Contoh Eksekusi Cepat

```bash
# 1. Clipping AI Standar (7 klip, 9:16)
python main.py --url "URL_VIDEO"

# 2. Dynamic Split-Screen (Berbasis Visual, TANPA TOKEN)
python main.py --url "URL_VIDEO" --split-screen --dynamic-split --split-trigger face

# 3. Dynamic Split-Screen (Berbasis Audio, Sorot yang bicara, butuh HF_TOKEN)
python main.py --url "URL_VIDEO" --split-screen --dynamic-split --split-trigger diarization

# 4. Camera Switch Sinematik (Butuh HF_TOKEN)
python main.py --url "URL_VIDEO" --camera-switch

# 5. Smart Separation Split-Screen (Auto-Zoom & Vertical Tracking)
python main.py --url "URL_VIDEO" --split-screen --dynamic-split --split-trigger face --split-auto-zoom --split-v-align 0.4

# 6. Output kotak (1:1) dengan Split-Screen
python main.py --url "URL_VIDEO" --ratio "1:1" --split-screen --dynamic-split --split-trigger face

# 7. Hook V2 + Segment Trimming (default)
python main.py --url "URL_VIDEO" --hook-v2

# 8. Hook V2 + Silence Trimming Agresif
python main.py --url "URL_VIDEO" --hook-v2 --silence-trim

# 9. Hook V2 tanpa Segment Trimming (render penuh)
python main.py --url "URL_VIDEO" --hook-v2 --no-segment-trim

# 10. Hook V2 Custom: 4 micro-hooks dengan gaya glitch
python main.py --url "URL_VIDEO" --hook-v2 --hook-v2-items 4 --hook-v2-style "glitch_fast"
```

> [!IMPORTANT]
> Fitur diarization memerlukan persetujuan model Pyannote di HuggingFace dan token `HF_TOKEN` di file `.env`.

## 🗣️ AI Voice-Over Commentary

Aktifkan `--voiceover` untuk memutar narasi pembuka setelah hook jika ada. Studio menyusun naskah dari dialog yang dipertahankan dan mengirimkannya ke **edge-tts** untuk sintesis suara. Jika tersedia waktu per kata, Studio menyaring kata di luar rentang terpilih. Studio melewati narasi otomatis jika tidak ada dialog yang tersisa.

Pembuka memakai gambar diam dari awal bagian yang dipertahankan, gelombang suara, cahaya tepi, dan subtitle narator bila diaktifkan. Studio menyisakan jeda setengah detik setelah suara narator dan membulatkan durasi ke atas hingga satu frame penuh. Klip utama kemudian diputar dengan dialog dan subtitlenya sendiri. [Narasi Starwish](../extension/agent/starwish/README.md#narasi-pembuka-dengan-ai) memakai perhitungan waktu yang sama dengan suara lokal Supertonic 3 dan jeda tersendiri.

**Contoh penggunaan**
```bash
# Voice-over bahasa Inggris (Menggunakan default en-US-AvaNeural dan bahasa Inggris)
python main.py --url "URL_VIDEO" --voiceover

# Voice-over bahasa Indonesia dengan gaya reaksi
python main.py --url "URL_VIDEO" --voiceover --voiceover-lang id --voiceover-voice id-ID-ArdiNeural --voiceover-style reaction
```

**Opsi Konfigurasi:**
- `--voiceover-voice`: Pilih suara TTS (misal `en-US-AvaNeural`, `id-ID-GadisNeural`).
- `--voiceover-lang`: Bahasa script (`en` atau `id`).
- `--voiceover-style`: Gaya bahasa `analysis` (default), `reaction`, `lesson`, atau `summary`.
- `--voiceover-length`: Panjang naskah (`short` [default: 5-15 dtk], `normal` [20-40 dtk], `long` [40-60 dtk]).
- `--voiceover-volume`: Volume suara narator (default 1.0).
- Studio tetap menerima `--original-volume` untuk kompatibilitas. Opsi ini tidak memengaruhi narasi pembuka yang diputar terpisah.
- `--edge-glow`: Terapkan efek ambient edge glow ke **seluruh** video, tidak hanya di intro voice-over.
- `--edge-glow-mode`: Strategi edge glow (`default`, `smooth` [default], atau `full`). Pilihan `smooth` secara matematis menyesuaikan kecepatan putaran warna agar loop tidak terlihat patah.

## 🎵 Pengaturan BGM (Background Music)

- `--no-bgm`: Matikan fitur BGM sepenuhnya.
- `--bgm-mode ducking` *(default)*: **Sidechain Ducking** — volume BGM otomatis mengecil saat pembicara berbicara, lalu kembali naik saat jeda. Memberikan efek profesional seperti podcast atau video YouTube premium.
- `--bgm-mode background`: **Background Konstan** — BGM diputar pada volume rendah yang stabil sepanjang video tanpa penyesuaian dinamis. Paling cocok untuk konten yang memiliki sedikit jeda.

> 📁 **Pengaturan BGM:**
> Letakkan file `.mp3` bebas royalti ke folder `assets/bgm/<mood>/` (contoh: `assets/bgm/chill/`, `assets/bgm/epic/`, `assets/bgm/sad/`, `assets/bgm/upbeat/`, atau `assets/bgm/suspense/`). Script akan memilih lagu secara acak dari folder mood yang diminta oleh AI. Jika folder kosong, BGM akan dilewati secara otomatis.
>
> File BGM yang lebih pendek dari durasi video akan diloop otomatis (`-stream_loop -1`).
>
> Lihat `assets/bgm/README.md` untuk sumber yang direkomendasikan guna mengunduh BGM gratis.

## 🎬 Penjelasan Hook V2 & Segment Trimming

### Struktur Video Final

```
[Hook V2 Intro] → [CLIP UTAMA] → selesai
   ↑                    ↑
   Multi-hook cepat     Bagian ini yang dipengaruhi Segment Trimming
   (0.5-2 dtk × 3-4)
```

**Hook V2** dan **Segment Trimming** adalah dua fitur independen yang bekerja di bagian berbeda dari video.

### Hook V2 (Multi-Hook Intro)

Hook V2 membuat **intro cepat** di awal video berupa 3-4 potongan pendek (0.5-2 detik) yang diambil dari momen paling mencolok/kontroversial di dalam klip. Setiap potongan dipisahkan oleh transisi white flash atau glitch. Tujuannya: **menahan penonton agar tidak scroll** dalam 3-5 detik pertama.

```
Contoh Hook V2:
  [Potongan 1: "GAK ADA YANG BERANI" (1 dtk)] → ⚡flash → [Potongan 2: "SEMUA SALAH" (0.8 dtk)] → ⚡flash → [Potongan 3: "INI FAKTANYA" (1.2 dtk)] → [CLIP UTAMA]
```

### Segment Trimming (Pemangkasan Segmen)

Segment Trimming hanya berlaku di **clip utama** (setelah hook). AI menganalisis clip utama dan **membuang/memotong** bagian yang tidak menarik — bukan dipercepat, tapi **dipotong habis** lalu potongan bagus disambung langsung.

```
Contoh:
  Clip utama: detik 30 - 90 (durasi 60 detik)
  
  AI menemukan:
    ✅ Detik 30-55  : konten kuat, menarik
    ❌ Detik 55-58  : pembicara diam/basa-basi (dibuang)
    ✅ Detik 58-90  : punchline kuat

  Hasil: segmen 1 + segmen 2 disambung langsung
  Durasi final: 57 detik (3 detik filler hilang)
```

### Perbandingan Opsi

| Flag | Perilaku | Bagian yang Terpengaruh |
|---|---|---|
| *(default, tanpa flag)* | AI smart-trim bagian boring/filler | Clip utama saja |
| `--silence-trim` | AI trim lebih agresif — jeda >0.5 detik dibuang | Clip utama saja |
| `--no-segment-trim` | Tidak ada trim, render penuh start-to-end | Clip utama saja |

> [!NOTE]
> - **Hook V2 tidak terpengaruh** oleh ketiga opsi di atas. Hook V2 selalu mengambil potongan cepat sesuai yang AI pilih.
> - **`--no-hook` hanya mematikan Hook V1** (teaser glitch 3 detik). Hook V2 (`--hook-v2`) tetap berjalan meskipun `--no-hook` aktif. Kedua hook bersifat independen.
> - Segment Trimming dan Silence Trimming **bisa digunakan tanpa Hook V2**, cukup jangan tambahkan flag `--hook-v2`.
> - Jika AI menilai seluruh clip sudah padat dan menarik, `keep_segments` hanya berisi 1 segmen yang mencakup seluruh durasi (efeknya sama seperti `--no-segment-trim`).

---

## 🐍 Rekomendasi Konfigurasi (Notebook/Colab)

Berikut adalah konfigurasi yang telah teruji untuk hasil optimal di berbagai skenario.

### 1. Mode Standar (Standard Clipping)
Cocok untuk video umum di mana Anda menginginkan akurasi dan fokus terbaik.
```python
# Konstanta untuk Clipping Standar
URL_YOUTUBE = "https://www.youtube.com/watch?v=UXhdIF8kvCI"
JUMLAH_CLIP = 7
RASIO = "9:16"
FONT_STYLE = "DEFAULT"
GEMINI_MODEL = "gemini-2.0-flash"

!python main.py \
  --url "{URL_YOUTUBE}" \
  --clips {JUMLAH_CLIP} \
  --ratio "{RASIO}" \
  --font-style "{FONT_STYLE}" \
  --hook-duration 3 \
  --words-per-sub 5 \
  --face-detector yolo \
  --gemini-model "{GEMINI_MODEL}" \
  --no-bgm \
  --no-subs \
  --no-broll \
  --use-dlp-subs
```

### 2. Mode Split-Screen (Podcast)
Dioptimalkan untuk podcast dengan 2+ speaker menggunakan deteksi YOLO yang stabil.
```python
# Konstanta untuk Split-Screen
URL_YOUTUBE = "https://www.youtube.com/watch?v=UXhdIF8kvCI"
JUMLAH_CLIP = 3
RASIO = "9:16"
FONT_STYLE = "DEFAULT"
GEMINI_MODEL = "gemini-2.0-flash"

!python main.py \
  --url "{URL_YOUTUBE}" \
  --clips {JUMLAH_CLIP} \
  --ratio "{RASIO}" \
  --font-style "{FONT_STYLE}" \
  --hook-duration 3 \
  --words-per-sub 5 \
  --gemini-model "{GEMINI_MODEL}" \
  --no-bgm \
  --no-subs \
  --no-broll \
  --split-screen \
  --dynamic-split \
  --split-trigger face \
  --face-detector yolo \
  --use-dlp-subs
```

## 📂 Struktur Proyek

```text
opensource-clipping/
├── main.py                  # Entry point CLI
├── scripts/
│   ├── run_upload.py        # CLI auto-uploader YouTube
│   └── run_fb_upload.py     # CLI auto-uploader Facebook Pages Reels
├── pyproject.toml           # Dependensi & metadata proyek
├── .env.sample              # Template API key
├── .gitignore
├── README.md                # Dokumentasi (English)
├── docs/
│   └── README_ID.md         # Dokumentasi (Indonesia)
├── clipping/
│   ├── config.py            # Konfigurasi master & argparse
│   ├── engine.py            # Download → Transkripsi → Gemini AI
│   ├── diarization.py       # Pyannote speaker diarization
│   ├── metadata.py          # Normalisasi & QA metadata
│   ├── runner.py            # Orkestrator pipeline
│   └── studio/              # Modul mesin render video
├── extension/
│   ├── uploader/
│   │   ├── facebook/
│   │   └── youtube/
│   ├── agent/starwish/
│   ├── compat/
│   └── other/youtube_tracker/
└── web/                     # Web Studio
```

Lihat [panduan integrasi](../extension/README.md). Import lama dapat diaktifkan melalui `extension/compat/`. Tracker mengutamakan database lama jika ada. Database baru berada di `extension/other/youtube_tracker/data/`.

## 📊 Hasil (Results)

| 1 video 9:16 | 1 video split dari link youtube shorts |
|:---:|:---:|
| <a href="https://www.youtube.com/shorts/hTtU4iI-aKA"><img src="https://img.youtube.com/vi/hTtU4iI-aKA/0.jpg" width="250"></a><br><br>[**Tonton Contoh**](https://www.youtube.com/shorts/hTtU4iI-aKA)<br>*(Auto-Framing 9:16 Standar)* | <a href="https://www.youtube.com/shorts/RnoJqC8Yur4"><img src="https://img.youtube.com/vi/RnoJqC8Yur4/0.jpg" width="250"></a><br><br>[**Tonton Contoh**](https://www.youtube.com/shorts/RnoJqC8Yur4)<br>*(Mode Podcast Split-Screen)* |

## 🔄 Alur Pipeline

```mermaid
graph LR
    A[URL Video] --> B[Download Video]
    B --> C[Transkripsi Whisper]
    C --> D[Analisis Gemini AI]
    D --> E[QA Metadata]
    E --> F[Loop Render]
    F --> G[Crop Face-Track]
    F --> H[B-Roll + BGM]
    F --> I[Subtitle ASS]
    F --> J[Hook + Glitch]
    G & H & I & J --> K[MP4 Final + Thumbnail]
```

## 📤 Output

Untuk setiap klip, pipeline akan membuat folder `outputs/` dan menghasilkan:

| File | Deskripsi |
|---|---|
| `outputs/highlight_rank_N_ready.mp4` | Klip final dengan subtitle, B-roll, BGM |
| `outputs/thumbnail_rank_N.jpg` | Thumbnail otomatis dengan teks judul |
| `outputs/render_manifest.json` | Manifest berisi metadata semua klip |
| `outputs/metadata_preview.json` | Metadata dari Gemini (judul, tag, caption) |

## 🎵 Gaya Font

| Gaya | Font Utama | Font Penekanan | Cocok Untuk |
|---|---|---|---|
| `HORMOZI` | Montserrat | Anton | Bisnis / motivasi |
| `STORYTELLER` | Inter | Lora | Narasi / storytelling |
| `CINEMATIC` | Roboto | Bebas Neue | Film / dramatis |
| `DEFAULT` | Montserrat Black | Montserrat Medium | Serbaguna |

## 📺 Upload Otomatis ke YouTube

Proyek ini sekarang menyertakan uploader YouTube mandiri (standalone) dengan dukungan penjadwalan (scheduling) otomatis!

Jalankan perintah di bawah dari root proyek. Path relatif seperti `.credentials/`
dan `outputs/` mengikuti folder kerja saat menjalankan perintah.

1. Tempatkan file `youtube_token.json` Anda yang telah dikonfigurasi ke dalam folder `.credentials/` (buat foldernya secara manual jika belum ada).
2. Setelah proses render secara keseluruhan selesai, script secara otomatis akan membaca metadata dan file video dari dalam folder `outputs/` (contoh: `outputs/render_manifest.json`). Anda cukup jalankan script uploader:
   ```bash
   # Mode biasa (interval 24 jam, zona waktu Asia/Makassar)
   python scripts/run_upload.py

   # Atau jalankan dengan argumen kustom (contoh):
   python scripts/run_upload.py --interval-hours 12 --tz-name "Asia/Jakarta"
   ```
3. Untuk mengetes hanya dengan video pertama, jalankan dengan argumen `--test-mode`. Gunakan perintah `python scripts/run_upload.py --help` untuk melihat opsi timezone dan interval penjadwalan.

## 📘 Upload Otomatis ke Facebook Pages (Reels)

Proyek ini juga menyertakan uploader Reels Facebook Pages mandiri dengan dukungan penjadwalan native via Meta Graph API!

Jalankan perintah di bawah dari root proyek.

**Prasyarat:**
- Page Access Token (long-lived) Facebook dengan izin `pages_manage_posts` dan `pages_read_engagement`.
- Set `META_PAGE_ID`, `META_PAGE_ACCESS_TOKEN`, dan `META_GRAPH_VERSION` di file `.env` Anda.

**Cara Kerja:**
1. Memvalidasi Page Access Token terhadap Graph API.
2. Membaca jadwal post yang sudah ada untuk menentukan slot waktu berikutnya.
3. Upload setiap klip sebagai Reel: buat sesi → upload binary → poll status processing → publish/jadwalkan.
4. Klip pertama langsung di-publish jika belum ada antrian; klip berikutnya dijadwalkan dengan interval 5 jam (bisa dikonfigurasi).
5. Jika ada langkah yang gagal, batch **langsung berhenti** (tidak fallback ke publish langsung).

```bash
# Mode biasa (baca .env untuk META_PAGE_ID & META_PAGE_ACCESS_TOKEN)
python scripts/run_fb_upload.py

# Mode test — hanya upload klip pertama
python scripts/run_fb_upload.py --test-mode

# Interval kustom (3 jam antar video)
python scripts/run_fb_upload.py --interval-hours 3

# Lihat semua opsi
python scripts/run_fb_upload.py --help
```

| Argumen | Default | Deskripsi |
|---|---|---|
| `--manifest-file` | `outputs/render_manifest.json` | Input manifest dari pipeline clipping |
| `--result-file` | `outputs/fb_upload_results.json` | Output file JSON trace upload |
| `--updated-manifest` | `outputs/render_manifest_fb_uploaded.json` | Manifest terupdate dengan status upload |
| `--tz-name` | `Asia/Makassar` | Timezone untuk penjadwalan (format IANA) |
| `--interval-hours` | `5` | Jarak antar upload terjadwal (jam) |
| `--test-mode` | `false` | Upload hanya video pertama |

## 🧹 Pembersihan Disk (Cleanup)

Karena pipeline mengunduh video sumber (*source video*) berukuran penuh dan membuat berbagai file sementara (*temporary files* seperti .wav, .json, dan potongan .mp4), ukuran folder `outputs/` dan `uploads/` dapat membengkak seiring waktu. 

Kami menyediakan script bash sederhana untuk membersihkan semua file *temporary* tersebut dengan aman, dengan tetap mempertahankan video final dan histori pekerjaan (*job history*) Anda di `jobs.json`:

```bash
bash cleanup.sh
```

## ⭐ Riwayat Bintang

[![Grafik Riwayat Bintang](https://api.star-history.com/chart?repos=naufalrizqullah/opensource-clipping&type=date&legend=top-left)](https://www.star-history.com/?repos=naufalrizqullah%2Fopensource-clipping&type=date&legend=top-left)

## ❤️ Support & Contributing

Anda dipersilakan untuk berkontribusi, mendukung, memberikan bintang, melakukan fork, memberikan likes, atau memberi masukan apa pun. Dukungan Anda sangat berarti agar proyek open-source ini terus berkembang!

<p align="center">
  <a href="https://saweria.co/NaufalRizqullah17"><img alt="Dukung melalui Saweria" src="https://img.shields.io/badge/Saweria-Dukung%20Saya-orange?style=flat"></a>
  &nbsp;
  <a href="https://ko-fi.com/naufalrizqullah"><img src="https://ko-fi.com/img/githubbutton_sm.svg" alt="Support me on Ko-fi"></a>
</p>

## 📄 Lisensi

Open source. Bebas digunakan, dimodifikasi, dan didistribusikan.
