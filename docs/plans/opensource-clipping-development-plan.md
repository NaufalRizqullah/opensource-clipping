# Rencana pengembangan OpenSource Clipping

**Satu mesin clipping untuk CLI, Web Studio, agent, dan SaaS**

**Tahap 0–4, 5A dan 6–9 selesai dalam cakupan offline · 5B dilewati · Rilis komersial menunggu verifikasi** · 20 Desember 2026 · Branch `feat/saas` · Acuan awal `03aa017`

[Audit akhir](#audit-akhir-tahap-0-sampai-9) · [Kondisi saat ini](#2-titik-awal-di-repository) · [Struktur folder](#3-arsitektur-yang-dituju) · [API Python](#4-kontrak-publik-python-v1) · [Tahap 0–9](#5-urutan-implementasi) · [Pengujian](#6-verifikasi-dan-pemulihan) · [Keputusan](#7-keputusan-dan-catatan-kemajuan)

**Audit akhir 20 Desember 2026.** [Regresi offline](#hasil-akhir-setelah-kedua-perbaikan) mencatat 1.749 tes Python dan 21 tes Node.js lulus tanpa kegagalan. Satu tes SDK opsional dilewati dan satu tes inferensi langsung dikecualikan. Seluruh 14 tes notebook Studio lulus, termasuk delapan yang sebelumnya gagal.

## 1. Tujuan dan ukuran keberhasilan

Aplikasi baru cukup mengirim sumber video dan opsi pemrosesan, menerima progres, lalu mengambil hasil klip. Pengembang aplikasi tidak perlu mengatur urutan download, transkripsi, pemilihan highlight, dan render sendiri. Semua integrasi tambahan berkumpul di `extension/`, sejajar dengan `clipping/`.

Tiga demonstrasi berikut menjadi ukuran keberhasilan.

1. **Pemakai Python** dapat memasang paket di luar checkout, menjalankan satu video tanpa CLI atau FastAPI, dan memperoleh hasil terstruktur. Perubahan algoritma berlaku untuk semua pemakai jalur yang sama.
2. **Pengembang integrasi** dapat menambahkan uploader dengan membaca hasil render, atau membuat agent dengan memetakan permintaan dan hasil. Keduanya bisa diuji tanpa mengubah algoritma di `clipping/`.
3. **Tim SaaS** dapat menjalankan paket yang sama di worker, menyimpan progres per job, dan memberikan akses ke hasil milik pengguna. Login, kuota, penyimpanan, dan pembayaran tetap menjadi urusan aplikasi SaaS.

**Hasil Tahap 0.** Tes permanen merekam perbedaan runner dan Studio. CLI menulis manifest saat proses selesai, sedangkan Studio menyimpannya setiap kali satu klip selesai. Saat keduanya memakai satu alur, pengguna Studio tetap harus bisa mengambil klip yang sudah jadi meskipun mereka membatalkan sisa pekerjaan. Perbaikan kunci LiteLLM berjalan terpisah dari perubahan arsitektur.

**Hasil Tahap 1.** Pemanggil Python sekarang dapat memproses satu sumber melalui `ClippingEngine.run()`. API ini memakai satu runner, memeriksa berkas hasil dan mengembalikan klip yang sudah selesai ketika dibatalkan. Saat Tahap 1 selesai, CLI dan Studio masih memakai jalur masing-masing.

**Hasil Tahap 2 dan 3.** CLI, API Python dan Studio memakai satu alur pemrosesan. Facebook, YouTube, Tracker dan Starwish kini berada di [extension/](../../extension/README.md). Modul `clipping/` tetap di tempatnya.

**Hasil Tahap 4.** Aplikasi eksternal dapat memasang [wheel lokal](../packaging.md) dan memakai kontrak Python v1 tanpa menyalin source. Empat folder integrasi lama sudah keluar dari root. Lihat [panduan migrasi](../../extension/README.md) untuk import lama dan penggantian path skrip.

**Hasil Tahap 5A.** Starwish memakai [kontrak bersama](../../clipping/contracts.py) untuk MP4 lokal, hasil terverifikasi dan error. Profil ringan tetap memakai renderer workspace. MyCrew dilewati atas permintaan pemilik proyek.

**Hasil Tahap 6.** [API terkelola v1](../managed-api.md) menjalankan core melalui satu worker dengan antrean SQLite dan hasil privat. Dua akun uji hanya dapat mengakses job masing-masing. Studio tetap memakai `/api/jobs`.

**Hasil Tahap 7.** [Studio terkelola](../managed-studio.md) menyediakan login, riwayat pribadi, kuota harian, pratinjau dan unduhan di browser. Dua akun uji menyelesaikan alur pada dua versi wheel terpisah.

**Hasil Tahap 8.** [Sandbox kredit](../managed-billing.md) menguji saldo, akses per kanal dan estimasi biaya per job secara offline. Fitur ini nonaktif secara default. Harga dan paket komersial belum ditentukan.

**Hasil Tahap 9.** [Operasi satu mesin](../managed-operations.md) mencakup jejak per job, pengukuran enam job CPU, pencadangan dan pemulihan SQLite beserta media. Gangguan worker dan pengembalian versi teruji tanpa debit ganda. Pengukuran produksi dan verifikasi izin komersial masih terbuka.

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

Tabel ini merangkum kondisi awal. Bagian 5 mencatat hasil tes offline. Pengujian GPU, inferensi sungguhan dan pengukuran biaya produksi belum dilakukan.

| Area | Perilaku awal pada Tahap 0 | Konsekuensi untuk migrasi |
| --- | --- | --- |
| [CLI](../../main.py) dan [konfigurasi](../../clipping/config.py) | `build_config(argv)` memakai argparse dan direktori kerja. Mode batch mengatur folder per URL, mencoba memakai ulang Whisper, dan menulis `batch_manifest.json`. | Biarkan parsing, urutan batch, opsi cleanup, dan exit code di CLI. Satu permintaan inti mewakili satu sumber. |
| [Runner](../../clipping/runner.py) | `run_pipeline(cfg, whisper_model_instance=None)` mengatur pemrosesan, menambahkan `source_url`, menyimpan `render_manifest.json` di akhir, dan mengembalikan `list[dict]`. | Bungkus runner lebih dahulu. Pertahankan fungsi lama dan format daftar manifest bagi pemanggil yang sudah ada. |
| [Analisis](../../clipping/engine.py) dan [validasi provider](../../clipping/providers/validation.py) | Sudah ada pemilihan Gemini, NVIDIA, vLLM, dan LiteLLM serta pemeriksaan cache `gemini_response.json`. | Gunakan validasi yang ada. Ketika pengguna meminta bypass AI dan cache hilang, laporkan kegagalan tanpa memulai inferensi baru. |
| [Renderer](../../clipping/studio.py) dan [implementasinya](../../clipping/studio/core.py) | `clipping/studio.py` memuat berkas dari `clipping/studio/` berdasarkan path. `proses_klip()` dapat mengembalikan baris berstatus `failed`. | Periksa isi wheel serta status dan berkas aktual. Menghitung panjang manifest saja dapat melebihkan jumlah klip sukses. |
| [API Studio](../../web/api/routes/jobs.py), [model](../../web/api/models.py), [adapter konfigurasi](../../web/api/config_adapter.py) | `POST /api/jobs` mengembalikan HTTP 201. Studio menerima URL, upload, atau penggunaan ulang job. `build_config_from_payload()` menyusun konfigurasi per job. | Pertahankan model HTTP dan validasi sumber di web. Petakan ke kontrak inti setelah sumber dan hak akses diperiksa. |
| [Worker Studio](../../web/api/worker.py) dan [job store](../../web/api/store.py) | `submit_job()` menjadwalkan `_run_pipeline_sync()` di thread pool dengan batas satu job. Fungsi ini mengatur sendiri tahapan, progres, pembatalan, dan manifest per klip. Store memakai memori dan snapshot JSON. | Ganti isi pemrosesan secara bertahap. Pertahankan SSE, hasil parsial dan pemulihan status setelah restart. Evaluasi antrean persisten saat masuk layanan terkelola. |
| [Notebook](../../notebooks/) | Quick Start, Lib OpenSource Clipping, dan Kaggle vLLM memanggil `main.py`. Notebook server Kaggle memakai helper Studio. | Kompatibilitas perintah CLI dan proses startup Studio melindungi alur notebook yang berbeda. |
| [YouTube](../../extension/uploader/youtube/uploader.py) dan [Facebook](../../extension/uploader/facebook/uploader.py) | Kedua uploader membaca manifest serta memilih baris `success` dengan `video_path` ke file yang tidak kosong. Masing-masing mempunyai pencatatan status unggah sendiri. | Manfaatkan manifest sebagai penghubung. Uploader dapat berjalan setelah render atau pada proses terpisah. |
| [YouTube Tracker](../../extension/other/youtube_tracker/server.py) dan [database](../../extension/other/youtube_tracker/db.py) | Server memuat aset relatif terhadap berkasnya. SQLite berada di `youtube_tracker/youtube_tracker.sqlite3`. | Pisahkan lokasi kode dan data sebelum memindahkan server. Database lama harus tetap terbaca. |
| [Starwish](../../extension/agent/starwish/README.md) | Agen `0.57.1` sudah mempunyai [harness](../../extension/agent/starwish/opensource-clipping/harness.py), [alur job sendiri](../../extension/agent/starwish/opensource-clipping/workspace_job.py), render ulang, dan tiga profil paket. [Builder](../../extension/agent/starwish/prepare_core.py) menyiapkan 12 modul bersama beserta SHA-256. | Migrasikan agen yang ada. Jaga batas waktu, ketergantungan tiap profil, format hasil, dan kemampuan berjalan tanpa checkout. |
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
│   ├── compat/                      # Import lama jika diaktifkan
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
│   ├── studio/                       # Antarmuka SaaS Tahap 7
│   └── api/managed/                  # Backend terpisah, API /api/v1 dan worker
├── scripts/                          # Perintah pengguna dan helper lingkungan
├── notebooks/
├── tests/
├── docs/
├── main.py
└── pyproject.toml
```

Pohon di atas menampilkan bagian yang relevan untuk migrasi. Tambahkan kategori atau platform baru ketika ada implementasi nyata. Penerus import berada di `extension/compat/` dan hanya aktif bila ditambahkan ke jalur import.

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
| `ClipProgress` | Tahap, pesan, nomor klip bila relevan, persentase bila diketahui | Callback sinkron opsional. Sejak Tahap 2, Studio memetakan event ke `JobProgressEvent`, tujuh langkah UI, SSE, dan log. CLI boleh tetap menulis ke terminal. |
| `ClipResult` | Versi skema dan core, ID, status, klip valid, kegagalan per peringkat, peringatan, metrik yang tersedia, referensi manifest lokal bila ada | Turunkan dari hasil render yang sama. Setiap klip menyertakan peringkat, judul, interval sumber dan referensi MP4, thumbnail atau subtitle yang tersedia. |
| `ClipError` | Kode stabil, tahap, pesan publik, kemungkinan dicoba ulang, hasil parsial bila ada | Petakan kegagalan validasi, cache, sumber, provider, dan render. Simpan detail diagnostik internal terpisah dari respons pengguna. |

- **Input.** Gunakan `ClipRequest.from_dict(payload)` untuk data JSON. Sumber URL HTTP(S) mendukung `youtube`, `tiktok`, `instagram` dan `gdrive`. Untuk `local`, gunakan path MP4 tidak kosong di luar folder job. Pemanggil tepercaya harus memeriksa izin atas file atau URL sebelum meneruskannya. Jangan meneruskan path lokal bebas dari pengguna web.
- **Media.** Nilai awal `max_clips=7` dan `aspect_ratio="9:16"`. Rasio lain yang didukung adalah `16:9`, `1:1`, `3:4` dan `4:5`. Pilihan v1 meliputi `subtitles`, `use_dlp_subs` khusus YouTube, `use_hook_glitch`, `use_auto_bgm`, `use_broll`, `use_karaoke_effect` dan `video_scale_algo`. Skema, nilai, atau opsi yang tidak didukung ditolak saat validasi.
- **Konteks.** Beri setiap percobaan ID unik. Folder `work_dir/<job_id>/` berisi sumber unduhan, font, `tmp/` untuk render serta `outputs/` untuk hasil. Untuk bypass AI, siapkan `outputs/gemini_response.json` dari sumber yang sama lalu gunakan `use_cached_analysis=True`. Transkripsi tetap berjalan. Gunakan `whisper_model_instance` untuk memakai ulang model di memori.
- **Provider.** Pilih `ai_provider` di konteks. Konfigurasi membaca environment proses atau pemetaan `environ` yang diberikan pemanggil. API Python tidak memuat `.env` otomatis. Untuk akses LiteLLM per job, berikan `LITELLM_MODEL` dan `LITELLM_API_KEY` melalui pemetaan tersebut. SDK dapat memakai konfigurasi bawaannya jika kunci tidak diberikan. CLI dan Studio tetap memuat `.env` seperti sebelumnya.
- **Serialisasi.** `to_dict()` tersedia pada request, progres, hasil dan error. `ExecutionContext` tetap privat. Metadata distribusi `opensource-clipping`, banner CLI dan `core_version` menggunakan `clipping.__version__`. Versi pengembangan saat ini `1.18.0.dev1` dengan sumber versi di `clipping/contracts.py`.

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

Di luar hitungan tersebut, contoh Python di README dan bagian 4 berhasil dijalankan dengan koneksi jaringan diblokir serta komponen media tiruan. Saat pengujian Tahap 1, perubahan masih berada di working tree cabang `feat/saas` di atas `03aa017`.

**Kompatibilitas Starwish.** Perubahan `config.py` membuat tiga profil gagal pada pemeriksaan checksum yang membandingkan checkout aktif dengan revisi berbeda. [Tes workspace](../../tests/test_starwish_studio_core.py) kini membaca `config.py` dari objek Git lokal pada revisi [installer](../../extension/agent/starwish/opensource-clipping/install_render.sh) (`ef8567d`). Semua 11 checksum cocok. Tes tambahan membandingkan konfigurasi subtitle dan presisi Whisper dengan checkout aktif. Revisi installer dan daftar checksum tetap sama.

**Batas pekerjaan.** Satu job aktif per proses. Pembatalan menunggu batas tahapan atau render. Tes memakai sumber dan penyedia tiruan, tanpa menjalankan LLM lokal, mengunduh model, memakai GPU atau memanggil API berbayar. Belum ada pengujian render video sungguhan, isolasi multiproses atau instalasi wheel. Pada titik akhir Tahap 1, CLI, Studio dan notebook masih memakai jalur masing-masing; pengalihannya dikerjakan di Tahap 2.

### Tahap 2 — Satukan alur CLI, Studio, dan notebook

- [x] **2A.** [CLI](../../main.py) memetakan opsi lama ke `ClipRequest` dan `ExecutionContext` melalui `_job_inputs()`. Konfigurasi yang sudah divalidasi tetap berada di `config_override` sehingga `--reuse-source-video`, `--cleanup-source`, cookie, voice-over, watermark, folder per URL dan model Whisper yang dimuat ulang tidak hilang. Satu URL dan batch memakai `ClippingEngine()` yang sama; batch tetap dilanjutkan setelah satu URL gagal dan menulis `batch_manifest.json`.
- [x] **2B.** [Adapter Studio](../../web/api/config_adapter.py) menghasilkan request dan konteks dari URL, unggahan, atau `reuse_job_id` lewat `build_job_inputs()`. Upload dan video lama menjadi `prepared_source`, cookie memakai snapshot `youtube_cookies.for_download()`, cache tetap diperiksa sebelum unduh, dan `source_url` diambil dari job sebelumnya untuk reuse. Validasi berkas, path aset, `scratch_dir=.work`, provider, dan kunci tidak berubah.
- [x] **2C.** [`_run_pipeline_sync()`](../../web/api/worker.py) sekarang adapter tipis ke `ClippingEngine.run()`. Worker tetap mengurus antrean, `job_context`, trace/SSE, `ClipDetail`, hasil parsial, pembatalan dan `store.finish_job()`. Event `on_clip`, `on_event` dan `on_exception` menggantikan duplikasi urutan pipeline; diagnostik tetap masuk `scripts.studio_logging` dan pesan error lama dipertahankan.
- [x] **2D.** [Tes kesetaraan kanal](../../tests/test_channel_equivalence.py) menjalankan CLI, API Python dan worker dengan tiruan AI/media yang sama. Masing-masing mengunduh, mentranskripsi, menganalisis dan merender tepat satu kali per klip. Urutan pemrosesan di worker dihapus setelah tes lulus; docstring worker kini menggambarkan peran adapter.
- [x] **2E.** Tes `test_cli_notebook_*.py` memeriksa perintah CLI notebook, provider, cookie dan Whisper. Pada audit akhir, seluruh 14 [tes notebook Studio](../../tests/test_studio_notebook.py) lulus setelah nilai bawaan `START_LOCAL_VLLM` kembali ke `False`. Marker sel, bentuk argv, cookie jar privat dan perintah startup tetap sama.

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

`ExecutionContext` menyediakan opsi khusus untuk pemanggil tepercaya (`config_override`, `prepared_source`, `source_url`, `yt_cookies`, `probe_provider`, `validate_config`). Opsi tersebut tidak ada di `ClipRequest`, sehingga kunci dan flag kanal tidak masuk serialisasi, job store, SSE atau log. Worker memanggil validasi provider sekali sebelum memasuki runner, sehingga jalur service tidak melakukan probe jaringan vLLM. Tahap 2 tercatat di commit `567a624`.

#### Tinjauan ulang Tahap 2 · 20 Desember 2026

- [x] [CLI](../../main.py) meneruskan `RENDER_FAILED` bila render terhenti, termasuk setelah klip pertama tersimpan. Sumber tetap tersedia untuk dicoba lagi meskipun pengguna memilih `--cleanup-source`.
- [x] [Worker Studio](../../web/api/worker.py) membentuk tautan MP4 dari hasil yang sudah diperiksa oleh engine, termasuk saat job gagal sebagian atau dibatalkan. Progres diarization (5) muncul sebelum render (6), termasuk saat pemisahan pembicara gagal dan worker melanjutkan dalam mode biasa.
- [x] Tiga kasus di [tes kesetaraan kanal](../../tests/test_channel_equivalence.py) gagal sebelum perbaikan dan lulus sesudahnya. Kasusnya mencakup render terhenti, semua MP4 hilang dan sebagian MP4 hilang. [Tes worker](../../tests/test_worker.py) juga memeriksa urutan progres.

### Tahap 3 — Pindahkan integrasi ke satu folder `extension/`

Keempat implementasi sudah dipindahkan. Tabel berikut mencatat kompatibilitas saat Tahap 3 selesai. Penyesuaian jalur berikutnya dicatat di Tahap 4. [Panduan extension](../../extension/README.md) memuat contoh import dan perintah. MyCrew ditunda atas permintaan pemilik proyek.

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

#### Hasil verifikasi Tahap 3 · 20 Desember 2026

- [x] **3A · Facebook.** [Uploader](../../extension/uploader/facebook/) membaca manifest yang sama dan menyimpan status di `render_manifest_fb_uploaded.json`. Percobaan ulang melewati video yang sudah dijadwalkan.
- [x] **3B · YouTube.** [Uploader](../../extension/uploader/youtube/) tetap memakai `render_manifest_uploaded.json`. [Skrip penjadwalan ulang](../../extension/uploader/youtube/reschedule_youtube.py) sekarang mengimpor helper langsung dari modul implementasi. Sebelumnya helper tersebut tidak diekspor oleh paket. Kedua launcher dan utilitas YouTube dapat membuka `--help` tanpa SDK platform.
- [x] **3C · Tracker.** [Server](../../extension/other/youtube_tracker/server.py) membaca aset di lokasi baru. Kedua jalur server tetap menggunakan `youtube_tracker/youtube_tracker.sqlite3` di root repository. Dua rute refresh sekarang memanggil fungsi daftar sumber yang tersedia. Tes membuka salinan SQLite sintetis, mengubah status, mengekspor CSV dan JSON, lalu membuka ulang playlist. Database pengguna tidak disentuh.
- [x] **3D · Starwish.** [Builder](../../extension/agent/starwish/prepare_core.py) dan [loader](../../extension/agent/starwish/opensource-clipping/studio_core.py) membedakan checkout dan paket terisolasi. Profil full, manual dan providers lulus pemeriksaan lokal. Nama internal `opensource-clipping/`, fixture `color-bars.mp4` serta verifikasi SHA-256 dipertahankan. Perintah Python lama tetap tersedia. Jika alat eksternal membaca sumber secara langsung, arahkan ke [manifest agen baru](../../extension/agent/starwish/opensource-clipping/agent.yaml) atau folder hasil build.
- [x] **Dokumentasi.** [README](../../README.md), [changelog](../../CHANGELOG.md), panduan [YouTube](../../wiki/11-YouTube-Auto-Upload.md), [Facebook](../../wiki/16-Facebook-Reels-Uploader.md), [Tracker](../../wiki/17-YouTube-Tracker.md) dan [Starwish](../../extension/agent/starwish/README.md) memuat lokasi baru.

| Pengujian offline | Hasil |
| --- | --- |
| Regresi Python sebelum menambahkan dua berkas tes migrasi | 1.529 lulus, 8 gagal, 97 dilewati dan 1 dikecualikan oleh filter `not local_llm` |
| [Kompatibilitas extension](../../tests/test_extension_compatibility.py) dan [migrasi Tracker](../../tests/test_tracker_migration.py) | 19 lulus dalam pengujian terpisah |
| Uji ulang launcher, runner, CLI, worker dan kedua berkas tes migrasi | 69 lulus, termasuk 19 tes migrasi di atas |
| [Antarmuka Studio](../../tests/studio.test.cjs) | 21 lulus |

**Kegagalan yang tersisa.** Delapan tes [notebook Studio](../../tests/test_studio_notebook.py) juga gagal sebelum migrasi. [Notebook Kaggle](../../notebooks/kaggle-studio-server.ipynb) mengaktifkan `START_LOCAL_VLLM` sejak commit `a8fd4bc`, sedangkan tes mengharapkan nilai awal `False`. Mengganti nilai itu hanya pada salinan sementara membuat seluruh 14 tes notebook lulus. Hasil diagnosis ini tidak dihitung sebagai kelulusan regresi. Notebook dan tes aslinya tetap sama.

**Batas verifikasi.** Tes memakai tiruan untuk layanan eksternal dan pemrosesan AI. Pillow dan tzdata dimuat dari cache lokal ke direktori sementara. Tidak ada LLM lokal, upload sungguhan, login OAuth, atau publikasi marketplace. Perubahan Tahap 3 berada di working tree `feat/saas` di atas `567a624`. Rincian perubahan jalur sesudah migrasi ada di bawah.

### Tahap 4 — Siapkan paket yang bisa dipakai aplikasi lain

- [x] **4A.** [Konfigurasi Hatchling](../../pyproject.toml) memilih `main.py`, modul Python langsung di `clipping/`, `providers/` dan `studio/`. Instalasi memuat `main:main`, `clipping/studio.py`, implementasi renderer dan modul bersama. Import publik tidak membaca argumen CLI atau membuat folder kerja.
- [x] **4B.** [Profil paket](../packaging.md) memisahkan instalasi dasar, render CPU, pemrosesan otomatis dan fitur opsional. SDK YouTube tetap tersedia melalui [requirements aplikasi](../../requirements.txt). [Dependensi tes](../../requirements/requirements-test.txt) dan [constraints tes media](../../requirements/constraints-wheel-test.txt) terpisah. Whisper baru diimpor saat dibutuhkan.
- [x] **4C.** [Tes instalasi](../../tests/test_installed_package.py) membangun wheel secara offline, membuat dua lingkungan bersih di luar repository, lalu menjalankan `clipping --help` dan [contoh pemanggil terisolasi](../../tests/installed_consumer.py). Instalasi dasar memakai media tiruan. Profil render memakai FFmpeg, OpenCV dan FFprobe sungguhan.
- [x] **4D.** [Workflow paket](../../.github/workflows/package.yml) menyiapkan cache lalu menguji kontrak, kompatibilitas, batas import, isi wheel, instalasi dan media secara offline. [Panduan paket](../packaging.md) mencatat versi, skema, aset eksternal, lisensi MIT, opsi CPU/GPU dan langkah upgrade. Build lokal tidak memublikasikan paket.

#### Penyesuaian folder setelah Tahap 3 · 20 Desember 2026

Atas permintaan pemilik proyek, `facebook_uploader/`, `youtube_uploader/`, `youtube_tracker/` dan `starwish/` sudah dikeluarkan dari root. Semua penerus berada di [extension/compat/](../../extension/compat/). Untuk import lama, sertakan root checkout dan folder tersebut di `PYTHONPATH`. Ganti path perintah langsung, misalnya `python extension/agent/starwish/prepare_core.py` dan `python extension/other/youtube_tracker/server.py`. Launcher di `scripts/` tidak berubah.

Tracker tetap membaca `youtube_tracker/youtube_tracker.sqlite3` bila berkas lama ada. Pada checkout baru, Tracker membuat `extension/other/youtube_tracker/data/youtube_tracker.sqlite3`. [Tes database](../../tests/test_tracker_migration.py) mencakup kedua kondisi dengan berkas sintetis. Tidak ada migrasi data pengguna otomatis.

#### Hasil verifikasi Tahap 4 · 20 Desember 2026

**Artefak lokal.** `.cache/stage4-dist/opensource_clipping-1.18.0.dev0-py3-none-any.whl` dibuat dengan Python 3.12.11, uv 0.8.14 dan Hatchling 1.33.0. Tes memeriksa lisensi, modul renderer dan pengecualian file lokal tiruan saat build langsung. Hasil render CPU berupa MP4 H.264 320×180 dengan audio AAC, durasi 1,088 detik, thumbnail dan manifest. Transkripsi, pemilihan highlight, deteksi wajah dan pengambilan font memakai tiruan.

| Verifikasi offline | Hasil |
| --- | --- |
| Kontrak, CLI, engine, Studio, uploader dan migrasi extension | 137 lulus pada pengujian terarah |
| [Tes paket](../../tests/test_installed_package.py) dengan `OSC_TEST_RENDER=1` | 5 dari 5 lulus, termasuk render CPU dan pengecualian berkas lokal ketika membangun wheel langsung |
| Regresi Python dari salinan bersih dengan `-m "not local_llm"` | 1.553 lulus, 8 gagal, 98 dilewati, 1 dikecualikan. Tes render wheel dijalankan terpisah di atas |

Wheel yang dipasang oleh tes dan artefak lokal memiliki SHA-256 yang sama, `9e3c2401c8e016d0566ded3e30ef274c47018f30506fe507147f4f104e1ee58b`. Ketika membangun versi lain, hitung ulang checksum dari berkas yang akan dipasang. Hasil pengujian terarah dan regresi lengkap mencakup beberapa tes yang sama.

**Catatan regresi.** Delapan kegagalan berasal dari [tes notebook Studio](../../tests/test_studio_notebook.py) yang mengharapkan `START_LOCAL_VLLM = False`. Nilai bawaan notebook masih `True` seperti pada Tahap 3. Notebook dan tesnya tidak diubah. Satu tes komunikasi proses Starwish dengan provider tiruan sempat gagal pada percobaan awal dan lulus pada regresi ulang. Penyebab kegagalan sesaat itu belum dipastikan.

**Batas verifikasi.** Tidak ada LLM lokal, pemrosesan GPU, panggilan provider asli, unggahan atau publikasi. Profil `runtime` lengkap dan layanan CI belum dijalankan. Perubahan berada di working tree `feat/saas` di atas `567a624`. Catatan di bawah melanjutkan pekerjaan pada Tahap 5A.

### Tahap 5 — Hubungkan agent melalui batas yang sama

**5A · Starwish selesai dalam cakupan offline pada 20 Desember 2026**

- [x] [Adapter](../../extension/agent/starwish/opensource-clipping/agent_adapter.py) membuat `ClipRequest` dari MP4 yang sudah diperoleh workspace. [Workspace](../../extension/agent/starwish/opensource-clipping/workspace_job.py) menangani pemilihan otomatis dan interval manual. [Replay](../../extension/agent/starwish/opensource-clipping/reuse.py) mempertahankan rentang beserta pengaturan tiap klip. Validasi lampiran, pilihan provider, kuota, batas waktu dan pengiriman tetap menjadi tanggung jawab Starwish.
- [x] [Tes adapter](../../tests/test_starwish_adapter.py) membandingkan ketiga mode memakai video sintetis bersuara dan interval detik 1–21. Hasil mencakup satu klip per mode, peringkat dan timestamp yang sama, audio AAC, video H.264, SRT, JPEG dan metadata. Replay membaca `metadata.json` dan `transcript.json` tanpa mengulang transkripsi atau pemilihan. [Tes batch](../../tests/test_starwish_batch.py) memeriksa klip setelah peringkat ketiga di `clips_extra.zip`.
- [x] [Builder](../../extension/agent/starwish/prepare_core.py) mengemas 12 modul media bersama dan `contracts.py` dengan SHA-256 pada setiap profil. Profil terisolasi menggunakan kontrak v1 dan renderer Starwish. Menjalankan service penuh akan mengulangi pekerjaan yang sudah dilakukan workspace dan belum mencakup semua opsi penyuntingan agen.

#### Perbandingan build lokal

[Skrip pengukuran](../../extension/agent/starwish/benchmark_profiles.py) menjalankan setiap profil di proses baru. Angka ini berasal dari satu putaran pada laptop Windows dengan Python 3.12.11. Waktu mencakup build dan verifikasi lokal. Ukuran adalah jumlah byte file hasil build. Memori adalah puncak RAM proses builder tanpa proses anak.

| Profil | Waktu | Ukuran paket | File | RAM puncak | Perbedaan |
| --- | ---: | ---: | ---: | ---: | --- |
| `full` | 3,229 dtk | 569.119 byte | 73 | 21,43 MiB | Menyertakan installer Qwen dan pemilihan otomatis |
| `manual` | 3,505 dtk | 530.254 byte | 68 | 21,49 MiB | Tanpa installer Qwen, tetap membawa kebutuhan render dan Whisper |
| `providers` | 3,683 dtk | 582.063 byte | 75 | 24,67 MiB | Profil full dengan konfigurasi LiteLLM tiruan dan 60 dependensi yang dipatok di file tambahannya |

Semua profil mempunyai 42 entri versi workspace, 4 CUDA, 10 tool YouTube dan 12 tool unduh publik. Daftar ini dapat saling tumpang tindih. Pengukuran tidak memasang dependensi Linux, model atau driver. Ruang sesudah instalasi penuh, pemakaian GPU, biaya dan waktu job di platform belum diukur.

#### Verifikasi dan batas pekerjaan

[Kontrak adapter](../../extension/agent/starwish/ADAPTER.md) menjelaskan hasil langsung, anggota ZIP, status parsial dan error. Versi pengembangan `1.18.0.dev1` berlaku untuk wheel dan modul kontrak Starwish. Wheel hasil build tersimpan di `.cache/stage5-dist/`. Versi manifest agen tetap `0.57.1`.

| Kelompok | Hasil offline |
| --- | --- |
| Starwish dan instalasi wheel dengan FFmpeg dan FFprobe | 161 lulus, 8 tes transkripsi dilewati karena NumPy belum dimuat |
| Uji ulang seluruh tes transkripsi dengan NumPy 1.26.4 dari cache lokal | 30 lulus termasuk 8 yang sebelumnya dilewati. Total akhir kelompok terarah adalah 169 kasus unik lulus |
| Regresi Python pada salinan bersih dengan filter `not local_llm` | 1.564 lulus, 8 gagal, 99 dilewati dan 1 dikecualikan. Delapan kegagalan lama tetap di [notebook Studio](../../tests/test_studio_notebook.py) yang mengharapkan nilai awal `START_LOCAL_VLLM = False` |

Regresi lengkap dijalankan sebelum penajaman kode error sumber dan batas disk. Pengujian terarah terakhir mencakup perubahan itu, ketiga profil terisolasi, proses relay dengan provider tiruan, verifikasi ZIP serta instalasi wheel `1.18.0.dev1`. Hasil terarah tumpang tindih dengan regresi lengkap.

Tes memakai transkrip dan pilihan highlight tiruan, tanpa inferensi LLM lokal, akun platform, upload, unduhan model atau API berbayar. Perubahan berada di working tree `feat/saas` di atas `567a624`. Hasil Tahap 6 dicatat terpisah di bawah.

**5B · MyCrew dilewati atas permintaan pemilik proyek**

Belum ada implementasi, pemilihan jalur eksekusi atau pembuatan folder MyCrew. Daftar berikut disimpan untuk saat pekerjaan ini dibuka kembali.

- [ ] Konfirmasi format input dan output, autentikasi, eksekusi kode atau panggilan HTTP, izin jaringan, batas waktu, penyimpanan hasil, dukungan progres, serta siapa yang menyediakan dan membayar komputasi.
- [ ] Pilih eksekusi lokal bila runtime dapat memuat paket. Jika platform hanya menerima API eksternal, gunakan layanan tahap 6. Tulis tes pemetaan dari contoh resmi dan pisahkan data simulasi dari data terverifikasi.

**Selesai per agent bila** permintaan valid, error, dan hasil dapat diterjemahkan dengan benar. Catat hasil uji lokal dan uji platform secara terpisah. MyCrew tetap berstatus menunggu spesifikasi sampai mekanismenya diketahui.

### Tahap 6 — Jalankan core melalui backend terkelola

**Selesai secara offline pada 20 Desember 2026** · Branch `feat/saas`, working tree di atas `567a624` · Core `1.18.0.dev1`

- [x] **Terima job.** [FastAPI terkelola](../../web/api/managed/app.py) berjalan terpisah dari Studio. Operator memberikan token Bearer unik untuk setiap pemilik. Gunakan MP4 milik akun itu atau URL HTTPS MP4 langsung yang disetujui khusus untuk akun tersebut. Ukuran dan durasi diperiksa sebelum core berjalan. Opsi dibatasi dan klien tidak memilih path server, akun, kunci atau endpoint provider.
- [x] **Simpan dan jadwalkan.** [SQLite](../../web/api/managed/store.py) mencatat ID, pemilik, versi core, opsi aman, referensi sumber dan status `queued` dalam satu transaksi. `POST /api/v1/jobs` mengembalikan HTTP 202 dan URL status. Pengiriman bersamaan dengan kunci idempotensi dan payload yang sama memberikan ID yang sama. Payload berbeda menghasilkan 409. Restart setelah transaksi tidak memerlukan pengiriman ulang.
- [x] **Proses.** [Satu worker](../../web/api/managed/worker.py) mengunci satu proses dengan satu job aktif, memanggil `ClippingEngine.run()` dengan `ExecutionContext` dan folder terpisah per percobaan, mencatat progres dan memeriksa pembatalan. Gangguan sementara sebelum analisis boleh dicoba ulang. Job yang sudah memasuki analisis tidak otomatis memanggil provider lagi.
- [x] **Serahkan hasil.** [Verifikasi media](../../web/api/managed/media.py) memeriksa video dengan FFprobe dan menyalin artefak terpilih ke penyimpanan privat. Pengguna dapat mengambil video, subtitle dan thumbnail yang tersedia, termasuk hasil parsial. Status, unduhan, pembatalan dan penghapusan memeriksa pemilik. Status akhir dan sumber upload memiliki retensi masing-masing. Direktori percobaan dibersihkan.
- [x] **Pulihkan.** [Tes gangguan](../../tests/test_managed.py) menghentikan worker setelah render sebelum pemindahan hasil dan setelah pemindahan sebelum transaksi status akhir. Worker baru membaca manifest inkremental atau indeks hasil. Dalam kedua skenario, satu MP4 tersimpan dari satu transkripsi, satu analisis tiruan dan satu render. Tidak ada langkah publikasi atau penagihan di worker.

#### Keputusan untuk satu mesin

SQLite merangkap antrean sehingga tidak ada celah antara penyimpanan dan penjadwalan. Direktori hasil dipindahkan secara atomik pada disk lokal yang sama. Pemulihan ini bergantung pada disk yang tetap tersedia. Batas awal yang dapat dikonfigurasi adalah 512 MiB, 60 menit per sumber, 7 klip, 1 upload bersamaan, 2 job per akun, 16 job seluruh server, 2 percobaan total dan retensi 24 jam. [Panduan server dan klien](../managed-api.md) mencakup konfigurasi, contoh permintaan, pengulangan dan batas operasional.

#### Bukti pengujian

| Kelompok | Hasil offline |
| --- | --- |
| [Backend terkelola](../../tests/test_managed.py) | 38 lulus. Termasuk dua identitas, pengiriman bersamaan, progres saat render tertahan, pembatalan, batas sumber daya, retensi, hasil parsial, gangguan penyimpanan dan pemulihan setelah restart |
| Python terarah | 161 lulus termasuk 38 tes di atas. FFmpeg CPU memotong satu detik dari MP4 sintetis tiga detik. FFprobe memeriksa sumber dan video yang diunduh |
| [Antarmuka Studio](../../tests/studio.test.cjs) | 21 lulus melalui Node.js |
| Regresi Python pada salinan bersih dengan filter `not local_llm` | 1.601 lulus, 8 gagal, 100 dilewati dan 1 dikecualikan. Delapan nama tes yang gagal identik dengan hasil Tahap 5A. [Tes notebook Studio](../../tests/test_studio_notebook.py) mengharapkan `START_LOCAL_VLLM = False` sementara notebook masih memakai `True` |

Regresi lengkap berjalan sebelum pemeriksaan tambahan direktori publik dan tes pemulihan di tengah render. Pengujian terarah terakhir mencakup keduanya. Server yang dimulai ulang setelah klip pertama dari dua klip selesai mengembalikan `partial` dengan satu klip tanpa mengulang pemrosesan. Kelompok tes Python saling tumpang tindih. Notebook dan pengujiannya tidak diubah.

**Batas verifikasi.** Pengujian memakai akun fiktif, sumber sintetis, HTTPX MockTransport, transkripsi dan provider tiruan. Tidak ada LLM lokal, unduhan model, panggilan provider asli, publikasi, uji biaya nyata atau penerapan ke server publik. Studio mempertahankan API, penyimpanan dan pengaturan lamanya. MyCrew tetap dilewati. Hasil Tahap 7 dicatat di bawah.

### Tahap 7 — SaaS pertama

**Selesai secara offline pada 20 Desember 2026** · Branch `feat/saas`, working tree di atas `567a624` · Core `1.18.0.dev1`

- [x] **Studio di browser.** [Klien terkelola](../../web/studio/index.html) tersedia di `/studio/` pada server Tahap 6. [Klien HTTP](../../web/studio/studio.js) mengirim MP4 atau URL langsung yang disetujui, jumlah klip, rasio dan pengaturan media ke `/api/v1`. Progres memakai [komponen bersama](../studio/job-ui.js) dengan Studio lama. Pratinjau memakai HTTP Range. Unduhan, pembatalan dan penghapusan tetap diperiksa oleh API. Tidak ada pipeline pemrosesan tambahan.
- [x] **Login dan riwayat.** [Sesi browser](../../web/api/managed/sessions.py) memakai kunci akses per akun dari operator, cookie `HttpOnly` dan nonce untuk perubahan data. Riwayat hanya menampilkan job akun aktif selama masa retensi. Sesi berakhir setelah delapan jam, logout atau restart. Data job tetap tersedia setelah login kembali.
- [x] **Kuota server.** [SQLite](../../web/api/managed/store.py) membatasi penerimaan job dan memperbarui hitungan dalam transaksi yang sama. Default yang dipilih untuk uji awal adalah 10 job per akun per hari UTC, dapat diubah dengan `daily_jobs`. Pengiriman idempoten dan percobaan ulang worker tidak dihitung dua kali. Pembatalan dan penghapusan tidak mengembalikan kuota. Migrasi untuk antrean lama dan dua permintaan bersamaan diuji.
- [x] **Uji terbatas dua akun.** [Pytest](../../tests/test_managed_studio.py) menjalankan FastAPI di loopback. [Playwright](../../tests/managed-studio.cjs) membuka Edge tanpa tampilan, lalu memeriksa login, pengaturan, pembuatan job, progres, pemutaran, unduhan, riwayat setelah reload dan logout. Akun kedua tidak dapat membaca hasil pertama. Pengguna tidak memerlukan akses ke filesystem server.
- [x] **Pembaruan dan pengembalian versi.** Aplikasi web yang sama diuji di luar checkout dengan wheel kandidat `1.18.0.dev1`, lalu dengan wheel lama `1.18.0.dev0`. Lokasi import diverifikasi sebelum pengujian. Kedua versi memakai direktori paket dan root data uji terpisah. [Panduan pengoperasian](../managed-studio.md#uji-versi-dan-pemulihan) menjelaskan cara menguji dan mengembalikan versi. Job aktif tidak dipindahkan antarversi.

#### Hasil uji browser terakhir

Sumber adalah MP4 sintetis tiga detik dengan audio, 320 × 180, 86.646 byte. Alice memakai unggahan pada viewport 1366 × 900. Bob memakai URL HTTPS yang diizinkan pada viewport 390 × 844 dengan respons lokal `MockTransport`. Renderer CPU menghasilkan klip dua detik, 16:9, tanpa subtitle. Setiap unduhan berukuran 144.111 byte dan identik dengan berkas privatnya.

| Core | Akun | Waktu antre | Waktu proses | Direktori hasil | Kegagalan |
| --- | --- | ---: | ---: | ---: | --- |
| `1.18.0.dev1` | Alice | 0,498 dtk | 1,462 dtk | 156.449 byte | 0 |
| `1.18.0.dev1` | Bob | 0,200 dtk | 0,739 dtk | 156.449 byte | 0 |
| `1.18.0.dev0` | Alice | 0,340 dtk | 0,539 dtk | 156.449 byte | 0 |
| `1.18.0.dev0` | Bob | 0,009 dtk | 0,495 dtk | 156.449 byte | 0 |

Waktu antre dihitung dari penerimaan job sampai worker mulai. Waktu proses dihitung dari awal worker sampai penyimpanan status akhir. Setelah dua job, total berkas privat termasuk SQLite, sumber upload dan hasil mencapai 444.600 byte per lingkungan. Ini adalah satu pengamatan per akun per versi. Biaya API eksternal selama pengujian Rp0. Listrik, komputasi, penyimpanan dan transfer produksi belum diukur.

#### Verifikasi dan batas pekerjaan

- **Python terarah.** 167 lulus. Satu tes browser yang dinonaktifkan secara default dijalankan terpisah dan lulus pada kedua versi wheel.
- **Studio lama.** 21 tes Node.js lulus.
- **Regresi Python.** Pada salinan terpisah dengan filter `not local_llm`, 1.608 lulus, 8 gagal, 101 dilewati dan 1 dikecualikan. Nama delapan [tes notebook Studio](../../tests/test_studio_notebook.py) yang gagal sama dengan Tahap 6. Tes mengharapkan `START_LOCAL_VLLM = False` sedangkan notebook masih memakai `True`. Notebook dan tesnya tidak diubah. Hasil regresi dan tes terarah saling tumpang tindih.

Tidak ada LLM lokal, unduhan model, kredensial asli, akses platform atau publikasi. Transkripsi, analisis, deteksi wajah dan aset eksternal memakai pengganti uji. Uji dua akun berlangsung berurutan di satu mesin. Pada akhir Tahap 7 belum ada penerapan publik, pengujian beban produksi, kredit, transaksi, auto-publish atau pembayaran. Hasil sandbox dicatat di bawah.

### Tahap 8 — Kuota, penggunaan dan penagihan

**Selesai dalam cakupan sandbox offline pada 20 Desember 2026** · Branch `feat/saas`, working tree di atas `567a624` · Core `1.18.0.dev1`

- [x] **Ukur penggunaan dan biaya simulasi.** [Pengukur](../../web/api/managed/usage.py) mencatat durasi dan ukuran sumber, waktu worker selama percobaan, hasil tersimpan serta byte transfer aktual di sisi aplikasi. Token masuk dan keluar memakai metadata provider jika dilaporkan. Waktu GPU hanya dicatat jika tersedia. Endpoint `GET /api/v1/jobs/{id}/usage` memeriksa pemilik lalu mengembalikan komponen, biaya per job dan per menit sumber. Tarif yang tidak diketahui tidak dianggap gratis.
- [x] **Pisahkan akses dan kredit.** [Akun dan ledger](../../web/api/managed/billing.py) membedakan akun SaaS dan akses marketplace yang sudah termasuk. Akun marketplace hanya memakai API Bearer dan tidak memakai saldo SaaS. [Studio](../../web/studio/studio.js) menampilkan saldo tersedia, ditahan dan terpakai saat `OSC_MANAGED_SANDBOX` diaktifkan. Tidak ada perubahan pada core, adapter agen atau uploader.
- [x] **Cegah saldo negatif dan debit ganda.** [Transaksi SQLite](../../web/api/managed/store.py) memasukkan job, menghitung kuota harian dan menahan kredit secara atomik. Status terminal dan penyelesaian kredit juga disimpan bersama. Ledger mencatat `grant`, `reserve`, `settle` dan `release` dengan ID unik. Penghapusan job mempertahankan hash kunci serta catatan audit. Retry dan restart tidak menambah reservasi.
- [x] **Uji kebijakan saldo.** [Tes permanen](../../tests/test_managed_billing.py) mengirim dua permintaan berbeda secara bersamaan dengan saldo dua kredit dan durasi 60,001 detik. Satu job diterima dengan HTTP 202 dan satu ditolak dengan 402. Saldo setelah penyelesaian adalah nol dan kuota harian hanya terpakai sekali. Mengulang event pemberian saldo tidak menggandakan kredit. Event dengan ID sama tetapi nilai berbeda ditolak dan batch dibatalkan.

#### Kebijakan percobaan

Satu kredit uji per menit sumber yang dimulai. Unggahan memakai durasi hasil FFprobe. URL menahan sejumlah kredit berdasarkan batas durasi akun. Hasil lengkap atau parsial yang valid memakai durasi sumber terukur dan melepaskan selisihnya. Job gagal atau dibatalkan mengembalikan seluruh kredit, sedangkan kuota harian tetap terpakai. Kredit uji tidak kedaluwarsa. [Panduan sandbox](../managed-billing.md) menyertakan konfigurasi, rumus, contoh rekonsiliasi dan batas penggunaan.

#### Hasil browser dan renderer CPU

Dua akun uji masing-masing menerima tiga kredit dengan batas sumber 120 detik. [Uji browser](../../tests/test_managed_studio.py) memakai sumber sintetis tiga detik, 86.646 byte, dan renderer CPU dari wheel terisolasi. Setiap job menyimpan 156.449 byte hasil dan mengirim 432.333 byte melalui pratinjau serta unduhan. Angka berikut berasal dari pengujian terakhir.

| Akun dan sumber | Kredit ditahan → dipakai → dilepas | Waktu worker | Penyimpanan saat laporan (byte-detik) | Unit simulasi per job | Unit simulasi per menit sumber |
| --- | --- | ---: | ---: | ---: | ---: |
| Alice, MP4 | 1 → 1 → 0 | 1,500 dtk | 763.672 | 1.902,650 | 38.052,994 |
| Bob, URL tiruan | 2 → 1 → 1 | 0,453 dtk | 296.875 | 855,645 | 17.112,894 |

Kedua akun menyisakan dua kredit. Skenario memakai 1.000 unit per detik worker, 1.000.000 unit per GiB-hari hasil dan 1.000.000 unit per GiB transfer. Tarif GPU dan inferensi disetel nol untuk uji CPU dengan provider tiruan. Detik GPU tidak dilaporkan. Tes terpisah memasukkan token dan waktu GPU sintetis untuk memeriksa rumus. Biaya API eksternal selama uji Rp0. Estimasi per menit dihitung dari durasi sebenarnya dan dapat berubah selama hasil disimpan atau ditransfer.

#### Verifikasi dan batas pekerjaan

- **Python terarah.** 187 lulus termasuk 20 tes sandbox. Satu tes browser opt-in dijalankan terpisah dan lulus.
- **Studio lama.** 21 tes Node.js lulus.
- **Regresi Python.** Pada salinan terpisah dengan filter `not local_llm`, 1.628 lulus, 8 gagal, 101 dilewati dan 1 dikecualikan. Delapan [tes notebook Studio](../../tests/test_studio_notebook.py) yang gagal identik dengan Tahap 7. Tes mengharapkan `START_LOCAL_VLLM = False` sedangkan notebook masih memakai `True`. Notebook dan tesnya tidak diubah. Regresi dan tes terarah saling tumpang tindih.

Tidak ada LLM lokal, unduhan model, panggilan API berbayar, pengujian GPU asli, pembayaran atau penerbitan otomatis. Satuan uji dan batas durasi dipilih untuk menguji mekanisme. Biaya produksi, harga jual, batas paket komersial, pembagian pendapatan serta metode pembayaran tetap menunggu data operasional dan keputusan bisnis. Simulasi pemulihan dicatat di Tahap 9.

### Tahap 9 — Kesiapan produksi

**Simulasi offline satu mesin selesai pada 20 Desember 2026** · Branch `feat/saas`, working tree di atas `567a624` · Core `1.18.0.dev1`

- [x] **Telusuri job.** [Pengukuran worker](../../web/api/managed/telemetry.py) dan [penyimpanan SQLite](../../web/api/managed/store.py) merekam waktu antre, tahap, RSS proses dan hasil setiap percobaan. Perintah `trace` membaca ID, versi core dan tahap tanpa mencantumkan kunci, akun, URL, path, pesan kesalahan mentah atau transkrip. Percobaan yang dipulihkan memakai tahap terakhir yang tersimpan. Waktu dan memori yang tidak diketahui tetap `null`.
- [x] **Ukur beban lokal.** Enam job dalam satu antrean, dua per durasi, selesai dalam satu percobaan. Sampel singkat dengan transkripsi dan analisis tiruan belum mendukung penambahan worker. Pertahankan satu worker dan kunci eksklusif.
- [x] **Uji gangguan.** [Tes permanen](../../tests/test_managed_ops.py) memeriksa antrean penuh, kegagalan tulis karena disk penuh, penghentian normal, proses mati di tengah transaksi, pemulihan SQLite dan media, retensi, penghapusan serta perpindahan versi. [Perintah lokal](../../web/api/managed/ops.py) menolak snapshot rusak dan tidak menimpa direktori aktif.
- [x] **Inventarisasi komponen lokal.** [Panduan operasi](../managed-operations.md#tinjauan-komponen-sebelum-rilis) mencatat lisensi kode dan isi wheel, model, sumber font, 15 berkas musik, gambar, B-roll, codec serta bukti izin yang masih diperlukan.
- [ ] **Sebelum rilis komersial**, verifikasi ketentuan model, layanan dan hak atas setiap aset serta distribusi yang dipilih. Ukur kapasitas produksi, biaya provider, memori FFmpeg dan GPU serta waktu tunggu pada beban representatif. Keputusan penambahan worker mengikuti hasil tersebut.

#### Pengukuran CPU offline

Tes membuat MP4 sintetis H.264 160×90 pada 2 fps, memasukkan durasi 3, 90 dan 900 detik dua kali dalam urutan yang sama, lalu menjalankan satu worker. FFmpeg mendekode video sampai bagian akhir dan mengekspor satu detik terakhir dengan satu thread. Pengambilan sumber memakai upload privat. Transkripsi dan pemilihan klip memakai fixture. Waktu antre dipengaruhi posisi dalam antrean.

| Durasi sumber | Antre rata-rata | Waktu worker rata-rata | RSS puncak | Unit simulasi per job | Gagal |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 detik | 475,5 ms | 189,0 ms | 65,48 MiB | 189,0 | 0/2 |
| 90 detik | 669,0 ms | 205,5 ms | 65,44 MiB | 205,5 | 0/2 |
| 15 menit | 882,5 ms | 361,0 ms | 65,49 MiB | 361,0 | 0/2 |

Rata-rata per tahap dalam milidetik, dibulatkan hingga dua desimal.

| Tahap | 3 detik | 90 detik | 15 menit |
| --- | ---: | ---: | ---: |
| `source` | 38,40 | 38,14 | 42,20 |
| `configure` | 7,55 | 7,83 | 11,45 |
| `download` | 7,38 | 7,50 | 7,36 |
| `transcribe` | 7,57 | 7,21 | 7,59 |
| `analyze` | 11,52 | 11,32 | 11,14 |
| `metadata` | 7,38 | 7,21 | 7,41 |
| `prepare` | 7,16 | 7,24 | 7,84 |
| `render` | 53,63 | 71,96 | 219,42 |
| `finalize` | 13,12 | 12,71 | 13,62 |
| `publish` | 35,27 | 34,33 | 33,10 |

RSS diambil saat mulai, setiap 50 ms dan saat selesai pada proses Python yang mencakup server dan worker. Proses anak FFmpeg, VRAM dan lonjakan antar-sampel tidak terukur. Skenario sandbox memakai 1.000 unit per detik worker dan nol untuk komponen lain. Waktu worker dibulatkan ke milidetik per job. Keenam job memakai 36 dari 100 kredit uji. Biaya API eksternal Rp0. Angka ini tidak menetapkan harga, kapasitas produksi atau batas paket.

#### Bukti pemulihan

| Gangguan | Hasil yang diperiksa |
| --- | --- |
| Shutdown normal | Job aktif selesai. Job kedua tetap antre dengan satu reservasi dan bisa dilanjutkan. |
| Proses berhenti setelah promosi hasil dan sebelum commit kredit | SQLite membatalkan transaksi yang belum selesai. Saat restart, indeks hasil dipakai tanpa mengulang analisis. Video tetap dapat diunduh dan saldo terpotong satu kredit. |
| Database uji dirusak setelah pencadangan | Pemulihan ke root baru mempertahankan upload, video, ID, kuota dan saldo dua job. Hasil job pertama tetap dapat diunduh dan job kedua bisa diproses dari antrean. Pengiriman ulang mempertahankan ID dan tidak mendebit ulang. |
| Pemulihan lewat CLI tanpa sandbox | Perintah `backup` dan `restore` masing-masing memverifikasi dua berkas, yaitu database dan sumber uji. Perintah `trace` memberikan ID, versi core dan status antre yang sama sebelum dan sesudah pemulihan. |
| Checksum salah, file hilang, inventaris berubah atau target sudah ada | Pemulihan ditolak. Tidak ada target parsial yang dipublikasikan. |
| Antrean penuh dan simulasi disk penuh | Permintaan berlebih mendapat HTTP 429. Job gagal melepas kredit, sumber tetap dapat digunakan dan job berikutnya selesai. |
| Retensi dan penghapusan | Job yang dihapus tidak lagi dapat ditelusuri. Pembersihan membuang hasil dan rincian percobaan, menjaga sumber yang masih aktif dan mempertahankan ledger. |
| Pergantian wheel `dev0 → dev1 → dev0` | Pada satu database uji, worker `dev1` menolak antrean `dev0` sebelum mengambil job. Setelah kembali ke `dev0`, hasil dapat diunduh dengan ID yang sama, satu kuota dan satu debit. Percobaan ini memakai MP4 sintetis dan pengganti pemrosesan core. |

#### Verifikasi dan batas pekerjaan

- **Python terarah.** 200 lulus termasuk 13 tes operasi. Satu tes browser opt-in dijalankan terpisah dan lulus pada wheel `1.18.0.dev1` dengan dua akun, Edge dan renderer CPU. 21 tes Node.js Studio lama lulus.
- **Regresi Python.** Salinan terisolasi dengan filter `not local_llm` menghasilkan 1.640 lulus, 8 gagal, 102 dilewati dan 1 dikecualikan. Delapan kegagalan [tes notebook Studio](../../tests/test_studio_notebook.py) identik dengan Tahap 8. Notebook memakai `START_LOCAL_VLLM = True` sedangkan tes mengharapkan `False`. Notebook dan tesnya tidak diubah. Kelompok regresi dan tes terarah saling tumpang tindih.
- **Batas bukti.** Tidak ada LLM lokal, unduhan model, akun nyata, pembayaran, akses provider eksternal atau penerapan publik. Pemulihan teruji hingga titik snapshot di satu mesin. Perubahan setelah snapshot, termasuk penghapusan dan debit, perlu direkonsiliasi sebelum akses dibuka kembali. Kesiapan produksi komersial masih menunggu pemeriksaan di atas.

## 6. Verifikasi dan pemulihan

### Tes yang sudah tersedia

Jalankan per kelompok dari root repository dengan [dependensi tes](../../requirements/requirements-test.txt). Verifikasi Tahap 0 dan 1 mengaktifkan mode offline, membatasi thread pustaka numerik ke satu, menonaktifkan pemuatan plugin eksternal pytest dan mengecualikan penanda `local_llm`. Tahap 2 menambah pemeriksaan kesetaraan kanal. Tahap 3 menguji import lama dan baru, API tiruan dan salinan SQLite. Perintah berikut menjalankan kelompok tes utama.

```sh
# Kontrak dan API Python, konfigurasi CLI serta path FFmpeg
python -m pytest -q -m "not local_llm" tests/test_clipping_contracts.py tests/test_clipping_service.py
python -m pytest -q -m "not local_llm" tests/test_vllm_cli.py tests/test_ffmpeg_filter_escape.py

# Karakterisasi runner, worker dan kesetaraan tiga kanal tanpa model lokal
python -m pytest -q -m "not local_llm" tests/test_runner_compatibility.py tests/test_channel_equivalence.py

# CLI dan notebook
python -m pytest -q -m "not local_llm" tests/test_cli_compatibility.py tests/test_reuse_source_video.py tests/test_cli_notebook_cookies.py tests/test_cli_notebook_providers.py tests/test_studio_notebook.py

# Web Studio, progres, pembatalan dan penyimpanan
python -m pytest -q tests/test_worker.py tests/test_jobs.py tests/test_store.py tests/test_youtube_cookies.py tests/test_api_logging.py
node --test tests/studio.test.cjs

# Provider
python -m pytest -q tests/test_provider_cloud_contracts.py tests/test_vllm_web.py tests/test_litellm_provider.py

# Kompatibilitas extension, launcher dan migrasi Tracker
python -m pytest -q -m "not local_llm" tests/test_upload_launchers.py tests/test_extension_compatibility.py tests/test_tracker_migration.py

# Uji ulang gabungan setelah migrasi
python -m pytest -q -m "not local_llm" tests/test_extension_compatibility.py tests/test_tracker_migration.py tests/test_upload_launchers.py tests/test_runner_compatibility.py tests/test_channel_equivalence.py tests/test_worker.py

# Paket Starwish dan pemakaian ulang hasil. Riwayat Git lokal harus memuat revisi installer.
python -m pytest -q tests/test_starwish_package.py tests/test_starwish_manual_build.py tests/test_starwish_studio_core.py tests/test_starwish_providers.py tests/test_starwish_reuse.py
```

Untuk perubahan Starwish, lanjutkan dengan seluruh `test_starwish_*.py` dan `test_*_core.py` yang relevan. Pisahkan [tes render CPU dengan FFmpeg](../../tests/test_starwish_cpu_render.py) dari tes tiruan, tes GPU, dan uji sungguhan di marketplace. Jangan memakai upload sungguhan sebagai tes regresi.

### Verifikasi Tahap 5A

Dari root checkout, sediakan FFmpeg dan FFprobe di PATH serta Pillow dan NumPy di lingkungan tes. [Panduan adapter](../../extension/agent/starwish/ADAPTER.md) merinci pemetaan dan prasyarat.

```sh
python -m pytest -q -m "not local_llm" tests/test_starwish_adapter.py tests/test_starwish_reuse.py tests/test_starwish_batch.py tests/test_starwish_transcription.py tests/test_starwish_studio_core.py tests/test_starwish_package.py tests/test_starwish_manual_build.py tests/test_starwish_providers.py
python extension/agent/starwish/benchmark_profiles.py
```

### Verifikasi Tahap 6

Sediakan dependensi tes, FFmpeg dan FFprobe di PATH. Jalankan tes HTTP dan worker di direktori sementara melalui fixture pytest. Tes pemotongan MP4 akan dilewati bila FFmpeg atau FFprobe tidak tersedia.

```sh
python -m pytest -q -m "not local_llm" tests/test_managed.py tests/test_jobs.py tests/test_store.py tests/test_worker.py tests/test_clipping_contracts.py tests/test_clipping_service.py tests/test_channel_equivalence.py tests/test_runner_compatibility.py tests/test_api_logging.py tests/test_youtube_cookies.py
node --test tests/studio.test.cjs
```

### Verifikasi Tahap 7

Tambahkan tes sesi, kuota, riwayat dan pratinjau ke kelompok Tahap 6. Jalankan uji browser secara terpisah dengan [prasyarat dan perintah offline](../managed-studio.md#uji-offline). Gunakan wheel yang dipilih dari direktori aplikasi di luar checkout saat memeriksa pergantian versi.

```sh
python -m pytest -q -m "not local_llm" tests/test_managed.py tests/test_managed_studio.py
node --test tests/studio.test.cjs
```

### Verifikasi Tahap 8

Jalankan kelompok Tahap 6 dan 7 dengan tambahan [tes sandbox](../../tests/test_managed_billing.py). Tes browser opt-in dari Tahap 7 juga memeriksa saldo, reservasi URL, biaya simulasi dan unduhan kedua akun. Gunakan [petunjuk offline](../managed-studio.md#uji-offline) dengan FFmpeg, FFprobe, dependensi render dan browser yang telah terpasang.

```sh
python -m pytest -q -m "not local_llm" tests/test_managed_billing.py tests/test_managed.py tests/test_managed_studio.py
node --test tests/studio.test.cjs
```

### Verifikasi Tahap 9

Siapkan FFmpeg dengan `lavfi` dan `libx264`, FFprobe dan [dependensi tes](../../requirements/requirements-test.txt). Ikuti [panduan operasi](../managed-operations.md#uji-kapasitas-offline) untuk pembatasan thread, mode offline dan pembacaan hasil. Tes memakai direktori sementara dan menghentikan anak proses uji sendiri. Tes browser tetap mengikuti [panduan Studio](../managed-studio.md#uji-offline).

```sh
python -m pytest -q -m "not local_llm" tests/test_managed_ops.py tests/test_managed.py tests/test_managed_billing.py tests/test_managed_studio.py
python -m pytest -q -s -m "not local_llm" tests/test_managed_ops.py::test_cpu_queue_over_three_source_lengths
node --test tests/studio.test.cjs
```

### Verifikasi wheel di luar repository

Dengan cache uv serta FFmpeg dan FFprobe di PATH, jalankan dari PowerShell. [Panduan paket](../packaging.md#verifikasi-offline) menjelaskan profil dan prasyaratnya.

```powershell
$env:UV_OFFLINE = "1"
$env:UV_PYTHON_DOWNLOADS = "never"
$env:OSC_TEST_RENDER = "1"
python -m pytest -q -m "not local_llm" tests/test_installed_package.py
```

### Cara kembali bila ada regresi

| Gejala | Tindakan |
| --- | --- |
| Studio kehilangan hasil parsial atau mengulang analisis | Kembalikan perubahan integrasi worker terakhir. Pertahankan tes reproduksi dan perbaiki callback sebelum mengalihkan kembali. |
| Import, perintah atau packaging rusak setelah perpindahan | Kembalikan perpindahan integrasi tersebut beserta penyesuaian path. Pertahankan satu sumber implementasi. |
| Tracker menampilkan riwayat kosong | Hentikan penulisan, periksa lokasi database, lalu arahkan kembali ke data lama. Jangan menimpa database pengguna. |
| Profil Starwish gagal saat dipisahkan dari repository | Gunakan paket terakhir yang lolos verifikasi dan periksa daftar file, checksum serta lokasi modul. |
| Versi baru gagal pada job terkelola | Hentikan penjadwalan ke versi baru, selesaikan atau pulihkan job aktif, lalu gunakan versi worker dan core terakhir yang kompatibel. |

## 7. Keputusan dan catatan kemajuan

### Audit akhir Tahap 0 sampai 9

Audit lokal pada 20 Desember 2026 di branch `feat/saas`, working tree di atas `567a624`. Hasil per tahap di bagian 5 merupakan riwayat verifikasi pada saat itu. Hasil di sini menjadi acuan terbaru.

**Perbaikan notebook.** Delapan kegagalan berasal dari satu pemeriksaan di `configured_source()`. [Notebook Studio Kaggle](../../notebooks/kaggle-studio-server.ipynb) mengaktifkan instalasi model secara bawaan, bertentangan dengan [panduan Studio](../KAGGLE_STUDIO.md) dan kontrak uji. Hanya satu sel konfigurasi yang diubah. `START_LOCAL_VLLM = False` melewati persiapan, evaluasi dan penghentian server lokal. Pilihan eksplisit `True` tetap tersedia. Tes memeriksa proses dan GPU melalui tiruan. Tidak ada perubahan pada ekspektasi atau penanda tes. Hasil modul berubah dari 6 lulus dan 8 gagal menjadi **14 lulus**. [Workflow CI](../../.github/workflows/package.yml) kini menjalankan tes Studio serta dua modul tes notebook CLI.

**Regresi pembanding.** Dengan konfigurasi offline yang sama seperti Tahap 9, hasil berubah dari 1.640 lulus dan 8 gagal menjadi **1.648 lulus dan 0 gagal**. Jumlah yang dilewati tetap 102 dan satu tes inferensi langsung dikecualikan. Perbandingan ini dilakukan setelah perbaikan notebook, sebelum perbaikan tampilan batas akun.

**Temuan tampilan Studio.** Tes browser tambahan memperlihatkan batas 60 menit di form upload untuk akun dengan batas dua menit. [Studio](../../web/studio/studio.js) kini membaca batas akun sandbox dan memakai batas server saat sandbox tidak aktif. Jika durasinya bukan kelipatan satu menit, Studio menampilkan batas tersebut dalam detik. Aturan penerimaan, pembulatan kredit, saldo dan kuota server tetap sama.

**Pemeriksaan struktur.** Pada 57 berkas Python di `clipping/` dan `main.py` tidak ditemukan import langsung dari backend web atau extension. CLI dan kedua worker menggunakan `ClippingEngine.run()`. Empat direktori integrasi lama sudah keluar dari root. Pemeriksaan diff terhadap `567a624` dengan file baru disertakan mengenali 73 pemindahan file dan tidak menemukan penghapusan terpisah. [Starwish](../../extension/agent/starwish/ADAPTER.md) memakai kontrak v1 dan tetap memiliki renderer ringan sendiri.

#### Hasil akhir setelah kedua perbaikan

**1.749 tes Python lulus, 0 gagal, 1 dilewati dan 1 dikecualikan.** Pengujian diperluas pada salinan terisolasi dengan FFmpeg, FFprobe, dependensi media dari cache lokal, instalasi wheel di luar checkout dan browser Edge pada loopback. Tes semula yang dilewati karena lingkungan tidak lengkap kini dijalankan sejauh dependensi tersedia. Sebanyak 21 tes Node.js Studio lama juga lulus. Angka regresi pembanding di atas tidak dijumlahkan kembali.

| Tahap | Bukti yang diuji dalam regresi akhir | Lulus |
| --- | --- | ---: |
| 0 | Perilaku runner, isolasi kunci LiteLLM, penyimpanan job dan kontrak provider dengan data uji | 72 |
| 1 | Kontrak v1 dan layanan Python, termasuk pembatalan serta hasil parsial | 49 |
| 2 | Kesetaraan kanal, CLI, worker Studio lama dan ketiga modul tes notebook | 104 |
| 3 | Kompatibilitas import, launcher uploader dan migrasi SQLite Tracker | 32 |
| 4 | Batas import, isi wheel, instalasi dasar dan render CPU dari aplikasi terpisah | 5 |
| 5A | Seluruh modul `test_starwish_*.py`, termasuk profil paket, adapter dan render CPU | 759 |
| 6 | API pemilik job, antrean, batas media, pemulihan dan unduhan | 38 |
| 7 | Sesi, riwayat, kuota dan alur dua akun di browser | 7 |
| 8 | Saldo sandbox, akses marketplace terpisah, reservasi bersamaan dan idempotensi | 20 |
| 9 | Waktu per tahap, gangguan proses, pemulihan database dan media, retensi serta pergantian versi | 13 |
| Lintas tahap | Tes lainnya, termasuk renderer bersama, subtitle, anotasi waktu, provider dan alat Kaggle | 650 |
| **Total Python** | Setiap kasus lulus dihitung satu kali menurut modul tes | **1.749** |

- **Browser.** [Tes dua akun](../../tests/managed-studio.cjs) gagal sebelum perbaikan tampilan dan lulus setelahnya. Alice melihat batas 2 menit dan Bob 90 detik. Keduanya dapat merender, memutar dan mengunduh video sintetis. Tes ini sudah masuk angka Tahap 7.
- **CI.** Seluruh 312 kasus pada 20 modul yang dipilih workflow lulus dalam regresi lokal. Workflow GitHub Actions tidak dijalankan dari sini.
- **Batas verifikasi.** Satu tes SDK LiteLLM asli dengan respons tiruan dilewati karena dependensi opsional yang sesuai tidak tersedia di cache offline. Tes isolasi kunci dengan pengganti SDK tetap lulus. Satu tes `local_llm` untuk inferensi vLLM langsung dikecualikan dengan sengaja. Pytest melaporkan 223 peringatan.

**Cakupan yang masih terbuka.** Dari 49 butir checklist di bagian 5, 46 ditandai selesai dalam cakupan yang diuji. Dua butir MyCrew (5B) tetap dilewati sesuai keputusan pemilik proyek. Satu butir Tahap 9 menunggu pengukuran beban nyata, biaya dan izin komersial. Pembayaran masih berupa sandbox. Tes ini tidak menjalankan model lokal, mengakses provider atau platform secara langsung, menerbitkan video atau mengubah data pengguna.

#### Mengulang pemeriksaan offline

Gunakan checkout sementara dengan riwayat Git lokal untuk tes installer Starwish. Siapkan [dependensi tes](../../requirements/requirements-test.txt), cache uv, FFmpeg dan FFprobe di PATH. Uji media tambahan memakai profil [render](../packaging.md#verifikasi-offline). Untuk uji dua akun, gunakan [browser dan Playwright lokal](../managed-studio.md#uji-offline). Perintah berikut memakai PowerShell dalam sesi tes terpisah.

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$env:PYTHON_DOTENV_DISABLED = "1"
$env:RUN_LOCAL_LLM_TESTS = "0"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:LITELLM_LOCAL_MODEL_COST_MAP = "True"
$env:UV_OFFLINE = "1"
$env:UV_PYTHON_DOWNLOADS = "never"
$env:PIP_NO_INDEX = "1"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python -m pytest -q -m "not local_llm" tests/test_studio_notebook.py
python -m pytest -q -rs -m "not local_llm"
node --test tests/studio.test.cjs

# Regresi lengkap dengan dependensi media, Node.js, Playwright dan Edge yang sudah tersedia
$env:OSC_TEST_RENDER = "1"
$env:OSC_TEST_BROWSER_CHANNEL = "msedge"
$env:OSC_TEST_STUDIO_BROWSER = "1"
python -m pytest -q -rs -m "not local_llm"
```

### Keputusan per tahap

| Keputusan | Posisi awal | Bukti untuk meninjau kembali |
| --- | --- | --- |
| Lokasi core dan extension | `clipping/` tetap. Satu `extension/` di root dengan `uploader/`, `agent/`, dan `other/` | Arahan desain proyek |
| Implementasi layanan | Mulai dari wrapper sinkron atas runner yang ada | Tes karakterisasi dan kesetaraan kanal |
| Satu alur tiga kanal (Tahap 2) | `ClippingEngine` dan `run_pipeline()` dipakai bersama. Adaptor CLI/Studio menyimpan opsi kanal di `ExecutionContext`, bukan di `ClipRequest` | Tes kesetaraan kanal, kontrak callback dan batas isolasi job |
| Distribusi extension | Satu repository dengan wheel core mandiri. Extension dan penerus import tetap di checkout | Uji instalasi bersih dan kebutuhan distribusi tiap platform |
| Starwish | Pertahankan profil ringan dan modul bersama selama masih diperlukan | Hasil perbandingan build, batas sumber daya dan uji lingkungan agen |
| MyCrew | Tahap 5B dilewati atas permintaan pemilik proyek | Dokumentasi dan contoh resmi platform |
| Backend Tahap 6 | SQLite untuk status dan antrean, satu worker, berkas privat pada volume lokal yang sama | Uji pemulihan proses, batas disk dan kebutuhan lebih dari satu host |
| SaaS Tahap 7 | Studio pada origin API terkelola, login dengan kunci akses per akun, kuota harian di server. Infrastruktur produksi belum ditetapkan | Uji dua akun, pergantian versi wheel dan kebutuhan operasional |
| Kredit Tahap 8 | Sandbox opsional per kanal. Satu kredit uji per menit sumber yang dimulai. Pembayaran asli belum diaktifkan | Pengukuran biaya produksi dan kebijakan bisnis yang disetujui |
| Operasi Tahap 9 | Satu worker pada disk lokal. Cadangan terverifikasi dipulihkan ke direktori baru. | Waktu antre berkelanjutan, RSS seluruh proses, beban GPU dan provider, rekonsiliasi data serta izin distribusi |

Saat satu tahap selesai, catat commit, perubahan perilaku, perintah dan hasil tes, kompatibilitas yang terverifikasi, risiko tersisa serta langkah berikutnya. Perbarui [README](../../README.md), [Wiki](../../wiki/1-Home.md) dan [changelog](../../CHANGELOG.md) pada tahap yang mengubah perilaku pengguna. Tandai kotak selesai hanya jika ada bukti yang sesuai.
