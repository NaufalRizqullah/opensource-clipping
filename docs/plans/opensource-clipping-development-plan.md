# Rencana pengembangan OpenSource Clipping

**Satu mesin clipping untuk CLI, Web Studio, agent, dan SaaS**

**Tahap 0, 1 dan 2 selesai secara offline · Tahap 3 belum dimulai** · 19 Desember 2026 · Branch `feat/saas` · Acuan awal `03aa017`

[Kondisi saat ini](#2-titik-awal-di-repository) · [Struktur folder](#3-arsitektur-yang-dituju) · [API Python](#4-kontrak-publik-python-v1) · [Tahap 0–9](#5-urutan-implementasi) · [Pengujian](#6-verifikasi-dan-pemulihan) · [Keputusan](#7-keputusan-dan-catatan-kemajuan)

## 1. Tujuan dan ukuran keberhasilan

Aplikasi baru cukup mengirim sumber video dan opsi pemrosesan, menerima progres, lalu mengambil hasil klip. Pengembang aplikasi tidak perlu mengatur urutan download, transkripsi, pemilihan highlight, dan render sendiri. Semua integrasi tambahan berkumpul di `extension/`, sejajar dengan `clipping/`.

Tiga demonstrasi berikut menjadi ukuran keberhasilan.

1. **Pemakai Python** dapat memasang paket di luar checkout, menjalankan satu video tanpa CLI atau FastAPI, dan memperoleh hasil terstruktur. Perubahan algoritma berlaku untuk semua pemakai jalur yang sama.
2. **Pengembang integrasi** dapat menambahkan uploader dengan membaca hasil render, atau membuat agent dengan memetakan permintaan dan hasil. Keduanya bisa diuji tanpa mengubah algoritma di `clipping/`.
3. **Tim SaaS** dapat menjalankan paket yang sama di worker, menyimpan progres per job, dan memberikan akses ke hasil milik pengguna. Login, kuota, penyimpanan, dan pembayaran tetap menjadi urusan aplikasi SaaS.

**Hasil Tahap 0.** Tes permanen merekam perbedaan runner dan Studio. CLI menulis manifest saat proses selesai, sedangkan Studio menyimpannya setiap kali satu klip selesai. Saat keduanya memakai satu alur, pengguna Studio tetap harus bisa mengambil klip yang sudah jadi meskipun mereka membatalkan sisa pekerjaan. Perbaikan kunci LiteLLM berjalan terpisah dari perubahan arsitektur.

**Hasil Tahap 1.** Pemanggil Python sekarang dapat memproses satu sumber melalui `ClippingEngine.run()`. API ini memakai satu runner, memeriksa berkas hasil dan mengembalikan klip yang sudah selesai ketika dibatalkan. CLI dan Studio masih memakai jalur masing-masing.

| Prioritas | Tahap | Hasil yang bisa diperiksa |
| --- | --- | --- |
| P0 | 0–1 | Perilaku lama terdokumentasi dalam tes dan satu pemanggilan Python menghasilkan klip melalui runner yang ada |
| P0 | 2 | CLI dan Studio menjalankan tahapan bersama dengan perilaku masing-masing tetap terjaga |
| P1 | 3 | Uploader, tracker, dan Starwish berada di `extension/` dengan jalur kompatibilitas |
| P1 | 4 | Paket inti bisa dipasang dan diuji di luar repository tanpa memasang semua extension |
| P1 | 5 | Starwish memakai kontrak bersama sejauh didukung runtime. Integrasi MyCrew mengikuti spesifikasi yang terverifikasi |
| P2 | 6–7 | Backend terkelola dan SaaS pertama menggunakan paket inti yang sama |
| P3 | 8–9 | Pemakaian terukur, penagihan dapat diaudit, dan kapasitas diuji pada beban nyata |

Tahap 3 dan 4 boleh dikerjakan terpisah setelah batas paket jelas. Prototipe SaaS dapat dimulai setelah tahap 4 tanpa menunggu MyCrew atau migrasi penuh Starwish. Nomor tahap di sini mengikuti kebutuhan repository saat ini.

## 2. Titik awal di repository

Tabel ini merangkum kondisi awal. Bagian 5 mencatat hasil tes offline. Pengujian GPU, inferensi sungguhan dan pengukuran biaya belum dilakukan.

| Area | Perilaku awal pada Tahap 0 | Konsekuensi untuk migrasi |
| --- | --- | --- |
| [CLI](../../main.py) dan [konfigurasi](../../clipping/config.py) | `build_config(argv)` memakai argparse dan direktori kerja. Mode batch mengatur folder per URL, mencoba memakai ulang Whisper, dan menulis `batch_manifest.json`. | Biarkan parsing, urutan batch, opsi cleanup, dan exit code di CLI. Satu permintaan inti mewakili satu sumber. |
| [Runner](../../clipping/runner.py) | `run_pipeline(cfg, whisper_model_instance=None)` mengatur pemrosesan, menambahkan `source_url`, menyimpan `render_manifest.json` di akhir, dan mengembalikan `list[dict]`. | Bungkus runner lebih dahulu. Pertahankan fungsi lama dan format daftar manifest bagi pemanggil yang sudah ada. |
| [Analisis](../../clipping/engine.py) dan [validasi provider](../../clipping/providers/validation.py) | Sudah ada pemilihan Gemini, NVIDIA, vLLM, dan LiteLLM serta pemeriksaan cache `gemini_response.json`. | Gunakan validasi yang ada. Ketika pengguna meminta bypass AI dan cache hilang, laporkan kegagalan tanpa memulai inferensi baru. |
| [Renderer](../../clipping/studio.py) dan [implementasinya](../../clipping/studio/core.py) | `clipping/studio.py` memuat berkas dari `clipping/studio/` berdasarkan path. `proses_klip()` dapat mengembalikan baris berstatus `failed`. | Periksa isi wheel serta status dan berkas aktual. Menghitung panjang manifest saja dapat melebihkan jumlah klip sukses. |
| [API Studio](../../web/api/routes/jobs.py), [model](../../web/api/models.py), [adapter konfigurasi](../../web/api/config_adapter.py) | `POST /api/jobs` mengembalikan HTTP 201. Studio menerima URL, upload, atau penggunaan ulang job. `build_config_from_payload()` menyusun konfigurasi per job. | Pertahankan model HTTP dan validasi sumber di web. Petakan ke kontrak inti setelah sumber dan hak akses diperiksa. |
| [Worker Studio](../../web/api/worker.py) dan [job store](../../web/api/store.py) | `submit_job()` menjadwalkan `_run_pipeline_sync()` di thread pool dengan batas satu job. Fungsi ini mengatur sendiri tahapan, progres, pembatalan, dan manifest per klip. Store memakai memori dan snapshot JSON. | Ganti isi pemrosesan secara bertahap. Pertahankan SSE, hasil parsial dan pemulihan status setelah restart. Evaluasi antrean persisten saat masuk layanan terkelola. |
| [Notebook](../../notebooks/) | Quick Start, Lib OpenSource Clipping, dan Kaggle vLLM memanggil `main.py`. Notebook server Kaggle memakai helper Studio. | Kompatibilitas perintah CLI dan proses startup Studio melindungi alur notebook yang berbeda. |
| [YouTube](../../youtube_uploader/uploader.py) dan [Facebook](../../facebook_uploader/uploader.py) | Kedua uploader membaca manifest serta memilih baris `success` dengan `video_path` ke file yang tidak kosong. Masing-masing mempunyai pencatatan status unggah sendiri. | Manfaatkan manifest sebagai penghubung. Uploader dapat berjalan setelah render atau pada proses terpisah. |
| [YouTube Tracker](../../youtube_tracker/server.py) dan [database](../../youtube_tracker/db.py) | Server memuat aset relatif terhadap berkasnya. SQLite berada di `youtube_tracker/youtube_tracker.sqlite3`. | Pisahkan lokasi kode dan data sebelum memindahkan server. Database lama harus tetap terbaca. |
| [Starwish](../../starwish/README.md) | Agen `0.57.1` sudah mempunyai [harness](../../starwish/opensource-clipping/harness.py), [alur job sendiri](../../starwish/opensource-clipping/workspace_job.py), render ulang, dan tiga profil paket. [Builder](../../starwish/prepare_core.py) menyiapkan 12 modul bersama beserta SHA-256. | Migrasikan agen yang ada. Jaga batas waktu, ketergantungan tiap profil, format hasil, dan kemampuan berjalan tanpa checkout. |
| [Distribusi Python](../../pyproject.toml) | Nama distribusi `opensource-clipping`, import `clipping`, Python ≥3.10, perintah `clipping = "main:main"`. Versi paket `1.12.0`, banner CLI `1.15.0`, [changelog](../../CHANGELOG.md) terbaru `v1.17.8`. | Tetapkan sumber versi resmi untuk paket dan CLI sebelum rilis. Kelola versi agen dan skema secara terpisah. |

## 3. Arsitektur yang dituju

Gunakan pola *Ports and Adapters*. `clipping/` mendefinisikan cara memulai pemrosesan dan membaca hasilnya. Adapter menerjemahkan format masing-masing pemakai. Satu folder `extension/` menampung integrasi opsional berdasarkan perannya.

```text
opensource-clipping/
├── clipping/                         # Tetap di lokasi sekarang
│   ├── __init__.py                   # Ekspor API publik yang ringan
│   ├── contracts.py                  # Model permintaan, progres, hasil, error
│   ├── service.py                    # Pintu masuk Python
│   ├── runner.py                     # Koordinasi tahapan bersama
│   ├── engine.py                     # Akuisisi, transkripsi, analisis
│   ├── providers/                    # Provider AI yang sudah ada
│   ├── studio.py                     # Jalur import renderer yang ada
│   ├── studio/                       # Implementasi renderer
│   └── *_core.py                     # Logika media yang dipakai bersama
├── extension/
│   ├── uploader/
│   │   ├── facebook/
│   │   └── youtube/
│   ├── agent/
│   │   ├── starwish/
│   │   │   └── opensource-clipping/  # Pertahankan struktur paket agen
│   │   └── mycrew/                   # Setelah kontrak platform dikonfirmasi
│   └── other/
│       └── youtube_tracker/
├── web/                              # Web Studio yang sudah ada
├── scripts/                          # Perintah pengguna dan helper lingkungan
├── notebooks/
├── tests/
├── docs/
├── main.py
└── pyproject.toml
```

Pohon di atas menampilkan bagian yang relevan untuk migrasi. Nama `contracts.py` dan `service.py` masih usulan. Tambahkan kategori atau platform baru ketika ada implementasi nyata. Folder lama dapat menyisakan penerus import atau perintah selama masa kompatibilitas.

```mermaid
flowchart TD
    CLI["CLI dan notebook CLI"] --> API["API Python clipping"]
    WEB["Web Studio lokal"] --> LOCAL["Worker Studio"]
    LOCAL --> API
    AGENT["Adapter agent"] -->|Runtime native yang kompatibel| API
    AGENT -->|Jika platform mengizinkan| HTTP["API terkelola"]
    SAAS["Aplikasi SaaS"] --> HTTP
    HTTP --> JOB["Antrean dan worker"]
    JOB --> API
    API --> RUN["Runner dan modul media bersama"]
    RUN --> RESULT["ClipResult dan referensi berkas"]
    RESULT --> HOST["Hasil untuk aplikasi pemanggil"]
    RESULT --> MANIFEST["Manifest lokal yang kompatibel"]
    MANIFEST --> UP["Uploader pilihan pengguna"]
```

**Aturan dependensi**

- Core dapat berjalan tanpa `web/`, `extension/`, akun marketplace, database job, atau sistem pembayaran. Provider dan modul render yang sudah berfungsi tetap di `clipping/`.
- Adapter masuk seperti agent mengubah input menjadi permintaan dan menerjemahkan hasil kembali. Uploader memakai hasil yang sudah jadi. Tracker dapat berdiri sendiri tanpa memanggil mesin clipping.
- Aplikasi pemanggil memilih kapan menjalankan uploader. Kegagalan upload bisa dicoba lagi tanpa render ulang. Menjalankan clipping saja tidak menerbitkan konten.
- SaaS dapat berada di repository tersendiri dan memasang versi paket yang dipatok. Hanya kode pemetaan khusus integrasi yang perlu masuk `extension/` jika memang digunakan bersama. Hindari penyalinan source core, pemuatan plugin otomatis, dan penambahan layanan infrastruktur di tahap awal.

**Contoh penambahan integrasi.** Jika kelak dibutuhkan uploader TikTok, tempatkan logika unggah di `extension/uploader/tiktok/`. Gunakan manifest untuk memilih video yang valid dan membaca `tiktok_caption_final`. Simpan autentikasi, pemetaan metadata, status unggah dan tes khusus TikTok di luar core. Bukti bahwa pemisahan ini berhasil adalah satu hasil render dapat dipakai oleh uploader baru tanpa menjalankan Whisper, AI, atau FFmpeg lagi.

## 4. Kontrak publik Python v1

[Kontrak](../../clipping/contracts.py) dan [layanan](../../clipping/service.py) tersedia dari checkout repository. Impor publik hanya memakai pustaka standar. Untuk menjalankan video sungguhan, siapkan dependensi runtime dan kredensial terlebih dahulu. Contoh menggunakan Gemini dengan `GOOGLE_API_KEY` di environment proses. Ganti URL contoh dengan video yang boleh diproses.

```python
from threading import Event
from uuid import uuid4
from clipping import ClipRequest, ClippingEngine, ExecutionContext

request = ClipRequest(
    source="https://www.youtube.com/watch?v=EXAMPLE1234",
    source_platform="youtube",
    max_clips=3,
    aspect_ratio="9:16",
)
context = ExecutionContext(job_id=uuid4().hex, work_dir="work")
stop = Event()

result = ClippingEngine().run(
    request,
    context=context,
    on_progress=lambda event: print(event.stage, event.percent),
    is_cancelled=stop.is_set,
)
for clip in result.clips:
    print(clip.rank, clip.title, clip.artifacts["video"])
```

### 4.1 Data dan batas tanggung jawab

| Tipe | Isi | Pemetaan ke sistem sekarang |
| --- | --- | --- |
| `ClipRequest` | `schema_version`, sumber, platform, jumlah klip, rasio, dan opsi media yang didukung | `--clips` atau `clips` → `max_clips` → `cfg.jumlah_clip`. `--ratio` atau `ratio` → `aspect_ratio` → `cfg.pilihan_rasio`. |
| `ExecutionContext` | ID job, lokasi kerja dan hasil, pilihan perangkat, akses ke provider, cache, dan model yang dapat dipakai ulang | Dibangun oleh pemanggil tepercaya. File upload dan sumber yang dipakai ulang sudah diperiksa sebelum menjadi `cfg.file_video_asli`. Jangan serialisasi objek ini ke payload publik. |
| `ClipProgress` | Tahap, pesan, nomor klip bila relevan, persentase bila diketahui | Callback sinkron opsional. Pada Tahap 2, Studio akan memetakan event ke `JobProgressEvent`, tujuh langkah UI, SSE, dan log. CLI boleh tetap menulis ke terminal. |
| `ClipResult` | Versi skema dan core, ID, status, klip valid, kegagalan per peringkat, peringatan, metrik yang tersedia, referensi manifest lokal bila ada | Turunkan dari hasil render yang sama. Setiap klip menyertakan peringkat, judul, interval sumber dan referensi MP4, thumbnail atau subtitle yang tersedia. |
| `ClipError` | Kode stabil, tahap, pesan publik, kemungkinan dicoba ulang, hasil parsial bila ada | Petakan kegagalan validasi, cache, sumber, provider, dan render. Simpan detail diagnostik internal terpisah dari respons pengguna. |

- **Input.** Gunakan `ClipRequest.from_dict(payload)` untuk data JSON. Sumber URL HTTP(S) mendukung `youtube`, `tiktok`, `instagram` dan `gdrive`. Untuk `local`, gunakan path MP4 tidak kosong di luar folder job. Pemanggil tepercaya harus memeriksa izin atas file atau URL sebelum meneruskannya. Jangan meneruskan path lokal bebas dari pengguna web.
- **Media.** Nilai awal `max_clips=7` dan `aspect_ratio="9:16"`. Rasio lain yang didukung adalah `16:9`, `1:1`, `3:4` dan `4:5`. Pilihan v1 meliputi `subtitles`, `use_dlp_subs` khusus YouTube, `use_hook_glitch`, `use_auto_bgm`, `use_broll`, `use_karaoke_effect` dan `video_scale_algo`. Skema, nilai, atau opsi yang tidak didukung ditolak saat validasi.
- **Konteks.** Beri setiap percobaan ID unik. Folder `work_dir/<job_id>/` berisi sumber unduhan, font, `tmp/` untuk render serta `outputs/` untuk hasil. Untuk bypass AI, siapkan `outputs/gemini_response.json` dari sumber yang sama lalu gunakan `use_cached_analysis=True`. Transkripsi tetap berjalan. Gunakan `whisper_model_instance` untuk memakai ulang model di memori.
- **Provider.** Pilih `ai_provider` di konteks. Konfigurasi membaca environment proses atau pemetaan `environ` yang diberikan pemanggil. API Python tidak memuat `.env` otomatis. Untuk akses LiteLLM per job, berikan `LITELLM_MODEL` dan `LITELLM_API_KEY` melalui pemetaan tersebut. SDK dapat memakai konfigurasi bawaannya jika kunci tidak diberikan. CLI dan Studio tetap memuat `.env` seperti sebelumnya.
- **Serialisasi.** `to_dict()` tersedia pada request, progres, hasil dan error. `ExecutionContext` tetap privat. Nilai `core_version` mengikuti metadata distribusi `opensource-clipping`, dengan nilai cadangan `1.12.0` sesuai `pyproject.toml` untuk checkout tanpa instalasi.

Pertahankan default tiap kanal di adapter. Misalnya CLI memakai Whisper `medium` dan perangkat `auto`, sementara model permintaan Studio menetapkan `large-v3` dan `cuda`. Uji kesetaraan dengan opsi eksplisit yang sama. Tambahkan opsi ke kontrak ketika perilakunya sudah dipetakan. Opsi yang tidak didukung harus menghasilkan pesan jelas.

### 4.2 Hasil, progres, dan pembatalan

- **Sukses.** Masukkan klip ke `result.clips` setelah status render dan berkas diverifikasi. Simpan waktu sumber terpisah dari durasi MP4 akhir karena hook, narasi, dan trimming dapat mengubah durasi. Nilai yang tidak diukur tetap kosong.
- **Sebagian gagal.** Jika dua dari tiga render sukses, kembalikan dua klip, rincian satu kegagalan dan status `partial`. Adapter Studio mempertahankan status job `failed` dan tetap menampilkan dua klip. CLI lama tetap menerima daftar manifest lengkap. Bedakan kondisi ini dari AI yang hanya menemukan dua kandidat layak.
- **Dibatalkan.** Panggil `stop.set()` dari pemanggil atau callback. Runner memeriksa sinyal di batas tahapan dan antar-render. Event `render` dengan `clip_index=1` dikirim setelah baris pertama tersimpan. Hasil `cancelled` mempertahankan klip yang sudah selesai. Jika pembatalan bertepatan dengan penyelesaian, Studio tetap mengikuti `store.finish_job()`. Jangan menjanjikan penghentian FFmpeg seketika.
- **Tidak ada hasil.** API melempar `ClipError` dengan `NO_HIGHLIGHTS` saat kandidat kosong atau `RENDER_FAILED` saat semua render gagal. Ambil `error.partial_result` bila tersedia. Kode lain mencakup `INVALID_SOURCE`, `CACHE_MISSING`, `INVALID_CACHE`, `PROVIDER_CONFIG`, `PROVIDER_FAILED` dan `ENGINE_BUSY`.
- **Progres.** Urutan normal adalah `configure`, `download`, `transcribe`, `analyze`, `metadata`, `prepare`, `render` dan `finalize`. Persentase menunjukkan kemajuan tahapan. Hanya `completed` dengan MP4 yang sudah diperiksa mencapai 100%. Pemanggil menyatakan job selesai setelah hasil tersimpan dan bisa diakses. Jangan kirim 100% untuk job gagal atau dibatalkan.

### 4.3 Kompatibilitas manifest dan data sensitif

`render_manifest.json` tetap berupa daftar agar uploader lama bisa membacanya. Pertahankan `rank`, `status`, `video_path`, `video_exists`, `thumbnail_path`, kolom judul, metadata sosial dan atribusi yang tersedia. Jangan mengganti daftar dengan objek `ClipResult` atau menghapus baris yang gagal. Jika perlu, sediakan konversi dari hasil terstruktur ke manifest lokal dengan file yang sudah tersedia di mesin uploader.

**Perbaikan 0C.** [Model Studio](../../web/api/models.py) mengecualikan `litellm_api_key` dari serialisasi. [Route pembuatan job](../../web/api/routes/jobs.py) menyertakannya hanya dalam data sementara worker untuk inferensi LiteLLM. [Provider](../../clipping/providers/litellm.py) meneruskan kunci ke setiap panggilan SDK tanpa mengubah environment proses. [Store](../../web/api/store.py) membersihkan konfigurasi saat dibuat, diperbarui dan dimuat ulang.

Untuk layanan terkelola, petakan referensi hasil ke unduhan terotorisasi. Jangan mengirim path host, cookie, kunci provider, isi konfigurasi mentah atau pesan error internal kepada klien. Versi skema berkembang terpisah dari versi paket. Penambahan kolom opsional perlu tes pembaca lama, sedangkan perubahan yang memutus kompatibilitas memerlukan versi dan panduan migrasi.

## 5. Urutan implementasi

Kotak tercentang menunjukkan pekerjaan yang sudah diverifikasi. Pisahkan perubahan perilaku, perpindahan file, dan distribusi paket agar penyebab regresi mudah ditemukan.

### Tahap 0 — Rekam perilaku yang harus dipertahankan

- [x] **0A.** Catat hasil awal dan periksa ulang kelompok tes yang sama. Lingkungan Windows, Python 3.12.11, pytest 9.2.0 dan Node.js 24.18.0. Setiap kelompok dijalankan bergiliran pada salinan sementara, tanpa instalasi, GPU, model lokal, upload atau API berbayar.
- [x] **0B.** Tambahkan [11 tes karakterisasi](../../tests/test_runner_compatibility.py), [manifest sintetis](../../tests/fixtures/runner_manifest.json) dan [fixture bersama](../../tests/conftest.py). Runner serta worker memakai pengaturan setara dan tiruan untuk downloader, Whisper, AI, metadata dan render. Kedua uploader menjalankan pembacaan manifest dan seleksi kandidat asli tanpa mengirim permintaan unggah.
- [x] **0C.** Uji dengan kunci sintetis pada [API](../../tests/test_jobs.py), [store](../../tests/test_store.py), [worker](../../tests/test_worker.py) dan [provider](../../tests/test_litellm_provider.py). Enam tes awal gagal sebelum perbaikan dan lulus sesudahnya. Penambahan kasus snapshot gagal menghasilkan tujuh tes keamanan yang lulus.

#### Perilaku yang dikunci oleh tes 0B

| Skenario | Runner | Worker Studio |
| --- | --- | --- |
| URL berhasil | Daftar manifest, atribusi sumber, model Whisper yang diberikan diteruskan | Job selesai dengan klip yang valid |
| Sumber lokal | Gunakan file lama tanpa download | Gunakan file upload tanpa download |
| Cache tersedia | Lewati panggilan AI | Lewati panggilan AI |
| Cache diminta tetapi hilang | `ProviderConfigError` sebelum download | Job gagal sebelum download dan inferensi |
| Satu dari dua render gagal | Dua baris manifest menurut peringkat | Dua baris tersimpan, job gagal, satu klip tersedia. Kedua uploader hanya memilih klip sukses |
| AI tidak memilih klip | Kembalikan daftar kosong dan tulis manifest kosong | Job gagal tanpa manifest render baru |
| Provider gagal | Exception diteruskan ke pemanggil | Job gagal tanpa menjalankan renderer |

#### Penggunaan kunci setelah 0C

Kunci sintetis tidak muncul pada respons pembuatan, daftar, detail, SSE, validasi 422, log diagnostik, atau snapshot. Job baru tidak mewarisi kunci sebelumnya. Tes pemuatan ulang mencakup job selesai dan gagal, termasuk salinan kunci lama dalam pesan error, progres dan log job.

**Untuk instalasi lama**, mulai ulang backend agar snapshot aktif dibersihkan saat dimuat. Verifikasi ini memakai snapshot sementara. File pengguna, respons terdahulu dan cadangan lama tidak diubah selama pengujian. Ganti kunci yang mungkin sudah terekspos. Lihat [panduan LiteLLM](../providers.md#studio-usage).

#### Hasil verifikasi 17 Desember 2026

| Kelompok | Lulus sebelum | Lulus setelah | Gagal setelah | Dilewati setelah |
| --- | ---: | ---: | ---: | ---: |
| Karakterisasi runner dan worker | — | 11 | 0 | 0 |
| Studio backend | 48 | 54 | 0 | 0 |
| CLI dan notebook | 72 | 72 | 8 | 0 |
| Uploader | 12 | 12 | 0 | 0 |
| Provider | 59 | 62 | 0 | 1 |
| Starwish | 99 | 99 | 2 | 0 |
| Studio antarmuka web | 21 | 21 | 0 | 0 |
| **Total** | **311** | **331** | **10** | **1** |

Sebelum perubahan, 12 tes gagal dan satu dilewati. Semua 18 tes baru lulus. Dua tes lama di [tes LiteLLM](../../tests/test_litellm_provider.py) kini memeriksa petunjuk instalasi yang sudah digunakan aplikasi, `pip install -r requirements/litellm.txt`. Perilaku instalasi tetap sama.

Masalah yang sudah ada sejak pengukuran awal masih tercatat terpisah.

- Delapan [tes notebook Studio](../../tests/test_studio_notebook.py) mengharapkan `START_LOCAL_VLLM = False`. [Notebook Kaggle](../../notebooks/kaggle-studio-server.ipynb) saat ini menetapkan `True`. Tes berhenti pada pemeriksaan konfigurasi sebelum ada inferensi.
- Dua [tes logo Starwish](../../tests/test_starwish_reuse.py) memerlukan Pillow (`PIL`) yang belum tersedia di lingkungan tes.
- Satu tes dengan SDK LiteLLM asli dan respons tiruan dilewati karena paket opsional `litellm` belum terpasang. Pengujian isolasi kunci memakai fungsi pengganti SDK.

**Batas Tahap 0.** Pengukuran awal tidak mengubah default notebook atau memindahkan folder.

### Tahap 1 — Sediakan API Python di atas runner sekarang

- [x] **1A.** [Kontrak v1](../../clipping/contracts.py) memakai dataclass dan tipe standar. [Tes kontrak](../../tests/test_clipping_contracts.py) memeriksa impor tanpa paket eksternal, validasi, pemisahan akses provider dan serialisasi JSON.
- [x] **1B.** [Konfigurasi](../../clipping/config.py) memisahkan `build_runtime_config()` dari parsing CLI. Nilai default 97 argumen CLI tetap sama. [Service](../../clipping/service.py) memetakan opsi dan konteks tanpa membuat parser, mengubah `sys.argv` atau memanggil `sys.exit()`.
- [x] **1C.** [Ekspor publik](../../clipping/__init__.py) memuat dependensi media saat eksekusi. Setelah validasi, satu panggilan runner menghasilkan `ClipResult`. Status, lokasi di dalam folder hasil, ekstensi dan ukuran MP4 diperiksa. Interval sumber tetap terpisah dari durasi akhir. Pemanggil lama tetap menerima `list[dict]`.
- [x] **1D.** [Runner](../../clipping/runner.py) menerima callback opsional dan mempertahankan `whisper_model_instance`. Jalur API menyimpan manifest secara atomik setiap selesai satu klip. [Tes layanan](../../tests/test_clipping_service.py) membuktikan pembatalan setelah klip pertama, progres, kegagalan parsial, cache dan error yang aman.
- [x] **1E.** Setiap job API punya folder kerja sendiri. Render, glitch dan transisi memakai folder sementara per job. Studio memakai `outputs/<job_id>/.work/`. [Konteks skala](../../clipping/render_context.py) dipulihkan runner dan worker sesudah eksekusi. Tes dua job memeriksa file, kunci, algoritma skala dan direktori aktif. Panggilan API bersamaan dalam satu proses ditolak dengan `ENGINE_BUSY`.

#### Hasil verifikasi Tahap 1 · 17 Desember 2026

| Kelompok | Lulus | Gagal | Dilewati |
| --- | ---: | ---: | ---: |
| Kontrak dan layanan Python | 49 | 0 | 0 |
| Konfigurasi CLI dan path FFmpeg | 20 | 0 | 1 |
| Karakterisasi runner dan worker | 11 | 0 | 0 |
| Studio backend | 54 | 0 | 0 |
| CLI dan notebook | 72 | 8 | 0 |
| Uploader | 12 | 0 | 0 |
| Provider | 62 | 0 | 1 |
| Starwish | 100 | 2 | 0 |
| Studio antarmuka web | 21 | 0 | 0 |
| **Total** | **401** | **10** | **2** |

Angka di atas menggabungkan hasil terakhir per kasus dari kelompok tes pada bagian 6, termasuk pengujian ulang Starwish. Seluruh 49 tes API baru lulus. Sepuluh kegagalan lama tetap berasal dari nilai `START_LOCAL_VLLM` di notebook Studio dan ketiadaan Pillow untuk tes logo Starwish. Dua tes dilewati karena SDK LiteLLM dan FFmpeg belum terpasang. Tes konfigurasi vLLM hanya memeriksa argumen dan nilai konfigurasi.

Di luar hitungan tersebut, contoh Python di README dan bagian 4 berhasil dijalankan dengan koneksi jaringan diblokir serta komponen media tiruan. Perubahan masih berada di working tree cabang `feat/saas` di atas `03aa017`.

**Kompatibilitas Starwish.** Perubahan `config.py` membuat tiga profil gagal pada pemeriksaan checksum yang membandingkan checkout aktif dengan revisi berbeda. [Tes workspace](../../tests/test_starwish_studio_core.py) kini membaca `config.py` dari objek Git lokal pada revisi [installer](../../starwish/opensource-clipping/install_render.sh) (`ef8567d`). Semua 11 checksum cocok. Tes tambahan membandingkan konfigurasi subtitle dan presisi Whisper dengan checkout aktif. Revisi installer dan daftar checksum tetap sama.

**Batas pekerjaan.** Satu job aktif per proses. Pembatalan menunggu batas tahapan atau render. Tes memakai sumber dan penyedia tiruan, tanpa menjalankan LLM lokal, mengunduh model, memakai GPU atau memanggil API berbayar. Belum ada pengujian render video sungguhan, isolasi multiproses atau instalasi wheel. Pada titik akhir Tahap 1, CLI, Studio dan notebook masih memakai jalur masing-masing; pengalihannya dikerjakan di Tahap 2.

### Tahap 2 — Satukan alur CLI, Studio, dan notebook

- [x] **2A.** [CLI](../../main.py) memetakan opsi lama ke `ClipRequest` dan `ExecutionContext` melalui `_job_inputs()`. Konfigurasi yang sudah divalidasi tetap berada di `config_override` sehingga `--reuse-source-video`, `--cleanup-source`, cookie, voice-over, watermark, folder per URL dan model Whisper yang dimuat ulang tidak hilang. Satu URL dan batch memakai `ClippingEngine()` yang sama; batch tetap dilanjutkan setelah satu URL gagal dan menulis `batch_manifest.json`.
- [x] **2B.** [Adapter Studio](../../web/api/config_adapter.py) menghasilkan request dan konteks dari URL, unggahan, atau `reuse_job_id` lewat `build_job_inputs()`. Upload dan video lama menjadi `prepared_source`, cookie memakai snapshot `youtube_cookies.for_download()`, cache tetap diperiksa sebelum unduh, dan `source_url` diambil dari job sebelumnya untuk reuse. Validasi berkas, path aset, `scratch_dir=.work`, provider, dan kunci tidak berubah.
- [x] **2C.** [`_run_pipeline_sync()`](../../web/api/worker.py) sekarang adapter tipis ke `ClippingEngine.run()`. Worker tetap mengurus antrean, `job_context`, trace/SSE, `ClipDetail`, hasil parsial, pembatalan dan `store.finish_job()`. Event `on_clip`, `on_event` dan `on_exception` menggantikan duplikasi urutan pipeline; diagnostik tetap masuk `scripts.studio_logging` dan pesan error lama dipertahankan.
- [x] **2D.** [Tes kesetaraan kanal](../../tests/test_channel_equivalence.py) menjalankan CLI, API Python dan worker dengan tiruan AI/media yang sama. Masing-masing mengunduh, mentranskripsi, menganalisis dan merender tepat satu kali per klip. Urutan pemrosesan di worker dihapus setelah tes lulus; docstring worker kini menggambarkan peran adapter.
- [x] **2E.** Perintah CLI notebook, provider, cookie dan Whisper tetap diuji oleh `test_cli_notebook_*.py`; alur startup Studio oleh bagian `test_studio_notebook.py` yang tidak bergantung pada `START_LOCAL_VLLM`. Marker sel, bentuk argv, cookie jar privat dan perintah startup tidak diubah.

**Selesai bila** CLI dan Studio menggunakan satu implementasi alur untuk fitur yang sama. Kasus upload, sumber lama, cache hilang, gagal sebagian, pembatalan, dan pemulihan setelah restart lolos. Dua job dengan direktori berbeda tidak saling memakai hasil, konfigurasi, atau kredensial.

#### Hasil verifikasi Tahap 2 · 19 Desember 2026

| Kelompok | Lulus | Gagal | Dilewati |
| --- | ---: | ---: | ---: |
| Kontrak dan layanan Python | 49 | 0 | 0 |
| Kesetaraan CLI/API/Studio dan runner | 17 | 0 | 0 |
| CLI dan notebook CLI | 66 | 0 | 0 |
| Studio backend (worker, jobs, store, logging) | 45 | 0 | 0 |
| Notebook Studio | 6 | 8 | 0 |
| Seluruh tes (tanpa modul logo yang membutuhkan Pillow) | 1492 | 10 | 105 |

Delapan kegagalan notebook Studio masih disebabkan oleh nilai `START_LOCAL_VLLM = True` pada notebook; dua kegagalan Starwish masih memerlukan Pillow. Keduanya sudah tercatat di Tahap 1 dan sengaja tidak diubah agar default notebook dan cara pemanggilan lama tetap terjaga. Tes yang dilewati mencakup pemeriksaan SDK LiteLLM dan FFmpeg yang belum terpasang. Seluruh pengujian memakai tiruan tanpa LLM lokal, GPU, model asli atau panggilan API berbayar.

`ExecutionContext` kini memiliki seam hanya untuk pemanggil tepercaya (`config_override`, `prepared_source`, `source_url`, `yt_cookies`, `probe_provider`, `validate_config`). Seam itu tidak ada di `ClipRequest`, sehingga kunci dan flag kanal tidak masuk serialisasi, job store, SSE atau log. Worker memanggil validasi provider sekali sebelum memasuki runner, sehingga jalur service tidak melakukan probe jaringan vLLM. Perubahan masih berada di working tree cabang `feat/saas`.

### Tahap 3 — Pindahkan integrasi ke satu folder `extension/`

Migrasikan satu integrasi per perubahan. Mulai dari uploader yang sudah terpisah melalui manifest. Pindahkan Starwish terakhir karena lokasi file ikut menentukan isi paketnya.

| Urutan | Dari | Ke | Kompatibilitas yang diuji |
| --- | --- | --- | --- |
| 3A | `facebook_uploader/` | `extension/uploader/facebook/` | `from facebook_uploader import upload_manifest_to_facebook`, [launcher](../../scripts/run_fb_upload.py), jadwal dan status Facebook terdahulu |
| 3B | `youtube_uploader/` | `extension/uploader/youtube/` | `from youtube_uploader import upload_manifest_to_youtube`, [launcher](../../scripts/run_upload.py), pembuatan token dan penjadwalan ulang |
| 3C | `youtube_tracker/` | `extension/other/youtube_tracker/` | `python youtube_tracker/server.py`, aset statis, playlist dan riwayat SQLite lama |
| 3D | `starwish/` | `extension/agent/starwish/` | Jalur build dan import lama, tiga profil, checksum, fixture, input, hasil, serta render ulang |
| 5B | Integrasi baru | `extension/agent/mycrew/` | Tambahkan hanya setelah mekanisme eksekusi dan kontrak platform diketahui |

**Langkah untuk setiap perpindahan**

1. Catat import publik, referensi jalur, perintah dan tes sebelum memindahkan implementasi. Sisakan modul penerus kecil di jalur lama untuk nama yang masih digunakan. Kedua jalur harus menuju kode yang sama.
2. Perbarui referensi internal, tes, README dan Wiki pada perubahan yang sama. Pisahkan tes kompatibilitas jalur lama dari tes implementasi baru. Pertahankan lokasi relatif file yang ditentukan pengguna.
3. Uji dari root repository dan direktori kerja lain. Verifikasi pemasangan atau penggunaan satu extension tidak memuat extension lain. Hapus penerus hanya setelah keputusan kompatibilitas dan panduan migrasi diterbitkan.

**Pemeriksaan khusus**

- [ ] **Uploader.** Pertahankan `--help` tanpa SDK, argumen lama, zona waktu, dan file status terpisah `render_manifest_uploaded.json` serta `render_manifest_fb_uploaded.json`. [Tes launcher](../../tests/test_upload_launchers.py) memeriksa asal import hingga lokasi `__init__.py`. Periksa juga import helper di [skrip penjadwalan ulang](../../youtube_uploader/reschedule_youtube.py) terhadap ekspor [paket lama](../../youtube_uploader/__init__.py). Catat masalah yang sudah ada sebelum migrasi. Gunakan API tiruan untuk semua tes upload.
- [ ] **Tracker.** Tetapkan lokasi data lama secara eksplisit sebelum memindahkan `db.py`. Perbarui pemuatan modul lokal dan aset `static/`. Uji pada salinan SQLite sementara berisi playlist lama, termasuk baca, ubah status, ekspor dan buka ulang. Jangan membuat database kosong di lokasi baru saat database lama tersedia. Pastikan database dan file pendamping SQLite tidak terlacak Git.
- [ ] **Starwish.** Sesuaikan `SOURCE.parents[1]` di [builder](../../starwish/prepare_core.py) dan deteksi root di [loader](../../starwish/opensource-clipping/studio_core.py). Bedakan checkout pengembangan dan paket terisolasi. Periksa [build manual](../../starwish/build_manual.py), [build provider](../../starwish/build_providers.py), [manifest agen](../../starwish/opensource-clipping/agent.yaml), aturan `.starwishignore`, [Git ignore](../../.gitignore), [akhir baris Linux](../../.gitattributes), serta path di `tests/test_starwish_*.py` dan `tests/test_*_core.py`. Pertahankan nama internal `opensource-clipping/`, fixture `fixtures/color-bars.mp4` dan proses verifikasi SHA-256.
- [ ] **Dokumentasi.** Perbarui [panduan YouTube](../../wiki/11-YouTube-Auto-Upload.md), [Facebook](../../wiki/16-Facebook-Reels-Uploader.md), [Tracker](../../wiki/17-YouTube-Tracker.md), [panduan agen](../../starwish/README.md) dan tautan relatif di dokumen ini saat jalur target mulai berlaku.

**Selesai bila** hanya ada satu implementasi untuk setiap integrasi, perintah lama masih berfungsi, dan seluruh profil Starwish lulus pemeriksaan lokal tanpa bergantung pada checkout. Pemindahan ini tidak mengubah algoritma render atau mengunggah konten.

### Tahap 4 — Siapkan paket yang bisa dipakai aplikasi lain

- [ ] **4A.** Tetapkan berkas yang masuk distribusi secara eksplisit di `pyproject.toml`. Verifikasi `main:main`, `clipping/studio.py`, isi `clipping/studio/`, provider, modul bersama dan ketersediaan aset. Pastikan `import clipping` tidak membaca argumen CLI atau membuat folder kerja.
- [ ] **4B.** Petakan perbedaan [requirements aplikasi](../../requirements.txt), dependensi paket, dan [requirements tes](../../requirements/requirements-test.txt). Pisahkan SDK yang hanya dipakai uploader setelah mengecek seluruh pemakai. Jaga instalasi lama, jelaskan dependensi sistem seperti FFmpeg, serta opsi runtime CPU dan GPU.
- [ ] **4C.** Bangun wheel dan pasang di lingkungan bersih di luar repository. Uji import publik, `clipping --help`, pemanggilan dengan provider tiruan, lalu render media singkat dengan FFmpeg. Tes yang hanya lulus saat root repository ada di jalur import belum memenuhi syarat.
- [ ] **4D.** Tambahkan pemeriksaan otomatis kontrak, kompatibilitas, paket dan batas dependensi. Dokumentasikan versi yang dipatok, skema yang didukung, aset, lisensi serta cara upgrade. Pisahkan pembuatan paket lokal dari keputusan publikasi.

**Selesai bila** contoh pemakai eksternal bisa dijalankan dari instalasi bersih dengan dependensi profil yang dipilih, tanpa menyalin source, menjalankan server web, atau memasang seluruh extension.

### Tahap 5 — Hubungkan agent melalui batas yang sama

**5A · Starwish yang sudah berjalan**

- [ ] Petakan permintaan otomatis, rentang manual, dan `reuse` dari harness ke fitur yang tersedia. Pertahankan validasi, pengambilan lampiran, batas waktu, pilihan provider dan penyusunan berkas di adapter. Gunakan [roadmap Starwish](../../starwish/ROADMAP.md) untuk riwayat kemampuan dan pengujian.
- [ ] Uji satu kasus sederhana dengan berkas MP4 dan rentang manual. Bandingkan waktu sumber, jumlah hasil, urutan, audio, subtitle, thumbnail dan metadata. Lanjutkan ke pemilihan otomatis serta replay dengan `metadata.json` dan `transcript.json`. Jaga `clips_extra.zip` untuk hasil setelah peringkat ketiga.
- [ ] Bandingkan waktu, ruang instalasi, memori, dan dependensi untuk profil `full`, `manual`, dan `providers`. Gunakan service penuh hanya jika cocok. Jika profil ringan memerlukan modul terpilih, terus kemas modul tersebut dari sumber `clipping/` yang sama dengan checksum. Catat bagian yang masih khusus runtime.

**5B · MyCrew dan agent berikutnya**

- [ ] Konfirmasi format input dan output, autentikasi, eksekusi kode atau panggilan HTTP, izin jaringan, batas waktu, penyimpanan hasil, dukungan progres, serta siapa yang menyediakan dan membayar komputasi.
- [ ] Pilih eksekusi lokal bila runtime dapat memuat paket. Jika platform hanya menerima API eksternal, gunakan layanan tahap 6. Tulis tes pemetaan dari contoh resmi dan pisahkan data simulasi dari data terverifikasi.

**Selesai per agent bila** permintaan valid, error, dan hasil dapat diterjemahkan dengan benar. Catat hasil uji lokal dan uji platform secara terpisah. MyCrew tetap berstatus menunggu spesifikasi sampai mekanismenya diketahui.

### Tahap 6 — Jalankan core melalui backend terkelola

Mulai dari alur job yang sudah dikenal oleh Studio. Jaga `/api/jobs` untuk pengguna lama. Jika aplikasi eksternal membutuhkan kontrak HTTP berversi, sediakan adapter terpisah yang memanggil layanan job yang sama.

1. **Terima job.** Verifikasi pengguna dan kepemilikan sumber. Terapkan batas ukuran, durasi, jumlah klip, dan konkurensi. Terima referensi upload atau URL yang diizinkan. Pengguna eksternal tidak memilih path server, kredensial, atau endpoint provider.
2. **Simpan dan jadwalkan.** Simpan ID, pemilik, versi core, opsi aman dan status sebelum mengantrekan pekerjaan. Gunakan kunci idempotensi agar pengulangan permintaan identik mengembalikan job yang sama. Sediakan pemulihan ketika penyimpanan sukses tetapi pengantrean terputus.
3. **Proses.** Mulai dengan satu worker dan satu job aktif. Worker membuat konteks dan direktori unik per percobaan, memanggil API Python, meneruskan progres dan merespons pembatalan. Batasi percobaan ulang pada kegagalan sementara.
4. **Serahkan hasil.** Verifikasi file, simpan secara privat, lalu catat referensinya. Periksa kepemilikan saat membaca status, mengunduh, membatalkan atau menghapus job. Terapkan masa simpan dan pembersihan file sementara.
5. **Pulihkan.** Simulasikan worker mati setelah render dan sebelum status akhir tersimpan. Pastikan percobaan ulang tidak menggandakan hasil, biaya atau publikasi. Pilih database, antrean dan storage berdasarkan hasil uji ini serta kebutuhan operasional.

**Selesai bila** pengguna menerima ID sebelum render selesai, bisa mengikuti progres, membatalkan dan mengambil hasil miliknya. Dua akun tidak dapat membaca atau mengubah job satu sama lain. Status dapat dipulihkan setelah restart.

### Tahap 7 — SaaS pertama

- [ ] Gunakan ulang alur Web Studio untuk upload atau URL, pengaturan klip, progres, pratinjau dan unduhan. Tambahkan login, riwayat per pengguna dan kuota di server. Gunakan adapter HTTP dari tahap 6 tanpa membuat pipeline baru di frontend atau backend.
- [ ] Jalankan uji terbatas dengan dua akun dan media yang diizinkan. Catat waktu tunggu, waktu proses, kegagalan, pemakaian storage dan biaya. Tunda auto-publish dan pembayaran langsung dari cakupan awal.

**Selesai bila** pengguna dapat menyelesaikan satu alur dari sumber sampai unduhan tanpa akses ke filesystem server. Pembaruan versi core dapat diuji di lingkungan terpisah dan dikembalikan ke versi sebelumnya.

### Tahap 8 — Kuota, penggunaan dan penagihan

- [ ] Ukur biaya per menit sumber dan per job dari komputasi, inferensi, penyimpanan, dan transfer. Catat detik GPU hanya jika tersedia. Tentukan satuan kredit dan batas paket setelah ada data penggunaan.
- [ ] Pisahkan hak akses SaaS dan marketplace. Reservasi kredit saat job diterima, selesaikan sesuai penggunaan, dan lepaskan sisanya saat gagal atau dibatalkan sesuai kebijakan. Catat transaksi per job dan event secara idempoten.

**Selesai bila** pengujian sandbox membuktikan dua permintaan bersamaan tidak melampaui saldo dan pengiriman ulang event tidak menagih dua kali. Harga, pembagian pendapatan dan metode pembayaran tetap keputusan bisnis.

### Tahap 9 — Kesiapan produksi

- [ ] Ukur waktu antre, durasi tiap tahap, memori puncak, biaya dan rasio kegagalan pada sumber pendek, sedang dan panjang. Tambah worker berdasarkan antrean dan kapasitas yang terukur.
- [ ] Uji batas sumber daya, pemulihan database, penghentian worker, retensi data, penghapusan hasil dan pengembalian versi. Tinjau ketentuan penggunaan model, font, musik, aset dan distribusi sebelum rilis komersial.

**Selesai bila** simulasi gangguan bisa dipulihkan tanpa kehilangan data pengguna atau penagihan ganda. Tim dapat menelusuri job berdasarkan ID, versi dan tahap tanpa merekam kredensial atau transkrip mentah.

## 6. Verifikasi dan pemulihan

### Tes yang sudah tersedia

Jalankan per kelompok dari root repository dengan [dependensi tes](../../requirements/requirements-test.txt). Verifikasi Tahap 0 dan 1 mengaktifkan mode offline, membatasi thread pustaka numerik ke satu, menonaktifkan pemuatan plugin eksternal pytest dan mengecualikan penanda `local_llm`. Tahap 2 menambah pemeriksaan kesetaraan kanal dengan tiruan yang sama. Perintah di bawah memilih berkas yang sama.

```sh
# Kontrak dan API Python, konfigurasi CLI serta path FFmpeg
python -m pytest -q -m "not local_llm" tests/test_clipping_contracts.py tests/test_clipping_service.py
python -m pytest -q -m "not local_llm" tests/test_vllm_cli.py tests/test_ffmpeg_filter_escape.py

# Karakterisasi runner, worker dan kesetaraan tiga kanal tanpa model lokal
python -m pytest -q -m "not local_llm" tests/test_runner_compatibility.py tests/test_channel_equivalence.py

# CLI dan notebook
python -m pytest -q tests/test_cli_compatibility.py tests/test_reuse_source_video.py tests/test_cli_notebook_cookies.py tests/test_cli_notebook_providers.py tests/test_studio_notebook.py

# Web Studio, progres, pembatalan dan penyimpanan
python -m pytest -q tests/test_worker.py tests/test_jobs.py tests/test_store.py tests/test_youtube_cookies.py tests/test_api_logging.py
node --test tests/studio.test.cjs

# Provider
python -m pytest -q tests/test_provider_cloud_contracts.py tests/test_vllm_web.py tests/test_litellm_provider.py

# Uploader
python -m pytest -q tests/test_upload_launchers.py

# Paket Starwish dan pemakaian ulang hasil. Riwayat Git lokal harus memuat revisi installer.
python -m pytest -q tests/test_starwish_package.py tests/test_starwish_manual_build.py tests/test_starwish_studio_core.py tests/test_starwish_providers.py tests/test_starwish_reuse.py
```

Untuk perubahan Starwish, lanjutkan dengan seluruh `test_starwish_*.py` dan `test_*_core.py` yang relevan. Pisahkan [tes render CPU dengan FFmpeg](../../tests/test_starwish_cpu_render.py) dari tes tiruan, tes GPU, dan uji sungguhan di marketplace. Jangan memakai upload sungguhan sebagai tes regresi.

### Tes baru yang perlu ditambahkan

| Usulan berkas | Bukti yang dicari |
| --- | --- |
| `tests/test_channel_equivalence.py` | Selesai di Tahap 2. Input setara melalui CLI, API Python dan Studio menghasilkan manifest yang sama dengan tahap mahal sekali jalan. Perbedaan kanal tetap diuji terpisah |
| `tests/test_extension_compatibility.py` | Import lama dan baru, perintah dari direktori lain, seleksi kandidat upload, kegagalan unggah, dan pengulangan tanpa render |
| `tests/test_tracker_migration.py` | Database lama tetap terbaca, antarmuka statis tersedia dan tidak ada riwayat yang hilang |
| `tests/test_installed_package.py` | Wheel di lingkungan bersih memuat renderer dan API publik tanpa bergantung pada folder sumber atau extension |

### Cara kembali bila ada regresi

| Gejala | Tindakan |
| --- | --- |
| Studio kehilangan hasil parsial atau mengulang analisis | Kembalikan perubahan integrasi worker terakhir. Pertahankan tes reproduksi dan perbaiki callback sebelum mengalihkan kembali. |
| Import, perintah atau packaging rusak setelah perpindahan | Kembalikan perpindahan integrasi tersebut beserta penyesuaian path. Pertahankan satu sumber implementasi. |
| Tracker menampilkan riwayat kosong | Hentikan penulisan, periksa lokasi database, lalu arahkan kembali ke data lama. Jangan menimpa database pengguna. |
| Profil Starwish gagal saat dipisahkan dari repository | Gunakan paket terakhir yang lolos verifikasi dan periksa daftar file, checksum serta lokasi modul. |
| Versi baru gagal pada job terkelola | Hentikan penjadwalan ke versi baru, selesaikan atau pulihkan job aktif, lalu gunakan versi worker dan core terakhir yang kompatibel. |

## 7. Keputusan dan catatan kemajuan

| Keputusan | Posisi awal | Bukti untuk meninjau kembali |
| --- | --- | --- |
| Lokasi core dan extension | `clipping/` tetap. Satu `extension/` di root dengan `uploader/`, `agent/`, dan `other/` | Arahan desain proyek |
| Implementasi layanan | Mulai dari wrapper sinkron atas runner yang ada | Tes karakterisasi dan kesetaraan kanal |
| Satu alur tiga kanal (Tahap 2) | `ClippingEngine` dan `run_pipeline()` dipakai bersama. Adaptor CLI/Studio menyimpan opsi kanal di `ExecutionContext`, bukan di `ClipRequest` | Tes kesetaraan kanal, kontrak callback dan batas isolasi job |
| Distribusi extension | Satu repository dahulu. Paket inti dapat dipakai sendiri | Uji instalasi bersih dan kebutuhan distribusi tiap platform |
| Starwish | Pertahankan profil ringan dan modul bersama selama masih diperlukan | Hasil perbandingan build, batas sumber daya dan uji lingkungan agen |
| MyCrew | Mekanisme eksekusi belum ditetapkan | Dokumentasi dan contoh resmi platform |
| SaaS | Pisahkan kebijakan komersial dari core. Lokasi repository, teknologi antrean dan storage belum ditetapkan | Kebutuhan akses, biaya, pemulihan dan beban uji |

Saat satu tahap selesai, catat commit, perubahan perilaku, perintah dan hasil tes, kompatibilitas yang terverifikasi, risiko tersisa serta langkah berikutnya. Perbarui [README](../../README.md), [Wiki](../../wiki/1-Home.md) dan [changelog](../../CHANGELOG.md) pada tahap yang mengubah perilaku pengguna. Tandai kotak selesai hanya jika ada bukti yang sesuai.
