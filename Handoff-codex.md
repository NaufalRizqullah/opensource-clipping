# Pahami struktur folder extension

> Pahami dlu ini dimana nanti ini tujuannya kalau buat sass dll mudah karena ada adpater dari clipping moudel jadi tinggal pakai aja.
> plan awalnya nanti ada 
> -extension
> \--uploader
> \---facebook
> \---youtube
> \---dll
> \--agent
> \---starwish
> \---mycrew
> \--other
> \---dll
> \--dll
>
> supaya rapi di 1 folder extension (module clipiing tetap) 
>
> tapi coba km pahami dlu
>
> User context
>
> Attachments:
> - Howto - opensource-clipping-development-plan.md: `~/Downloads/Howto - opensource-clipping-development-plan.md`
> - opensource-clipping-development-plan.md: `~/Downloads/opensource-clipping-development-plan.md`

<details><summary>2 previous messages</summary>

> Saya akan baca kedua dokumen dan pakai skill `codebase-memory` untuk memahami modul clipping yang ada. Saya fokus dulu pada batas antara modul inti, adapter, dan folder `extension`, tanpa mengubah kode.
>
> Saya menemukan bahwa kedua uploader sudah bisa membaca hasil render lewat `render_manifest.json`. Starwish juga sudah ada dan berbagi beberapa modul dengan Studio, tetapi masih mengatur proses clipping sendiri. Ini membantu membedakan bagian yang cukup dirapikan dari bagian yang perlu antarmuka bersama.
</details>

Saya sudah memahami kedua dokumen dan mencocokkannya dengan codebase sekarang.

**Tujuan besarnya adalah menjadikan `clipping` sebagai engine mandiri yang bisa digunakan oleh berbagai aplikasi dan platform melalui adapter.** Jadi ketika nanti membuat SaaS, agent, atau integrasi baru, kita tinggal menggunakan engine yang sama.

## 1. Struktur yang kamu maksud

```text
opensource-clipping/
├── clipping/                 # Core engine tetap
│   ├── engine.py
│   ├── runner.py
│   ├── studio/
│   ├── providers/
│   └── ... 
│
├── extension/
│   ├── uploader/
│   │   ├── facebook/
│   │   ├── youtube/
│   │   └── tiktok/
│   ├── agent/
│   │   ├── starwish/
│   │   └── mycrew/
│   ├── other/
│   │   └── youtube_tracker/
│   └── ...
│
├── web/
├── notebooks/
├── scripts/
├── tests/
└── main.py
```

Kategori extension bisa berkembang sesuai kebutuhan.

## 2. Hubungan antarmodul

```text
 CLI       Web Studio       SaaS       Starwish       MyCrew
  │            │              │            │             │
  └────────────┴──────────────┴────────────┴─────────────┘
                              │
                    Universal Interface
                              │
                    ┌──────────────────┐
                    │     clipping     │
                    │                  │
                    │  Transcription   │
                    │  AI Highlights   │
                    │  Face Tracking   │
                    │  Subtitles       │
                    │  Rendering       │
                    └────────┬─────────┘
                             │
                         ClipResult
                             │
                ┌────────────┼────────────┐
             Facebook     YouTube      Download
```

Prinsipnya menggunakan **Hexagonal Architecture (Ports and Adapters)** seperti di dokumen.

- `clipping` bisa berjalan tanpa extension.
- Extension boleh menggunakan `clipping`.
- `clipping` tidak perlu mengetahui platform yang menggunakannya.
- Setiap platform menangani kebutuhan spesifiknya sendiri.
- Perbaikan algoritma clipping cukup dilakukan di satu tempat.

## 3. Gambaran penggunaan nantinya

Misalnya ketika membuat SaaS, secara konseptual cukup seperti ini.

```python
from clipping import ClippingEngine, ClipRequest

engine = ClippingEngine()

result = engine.run(
    ClipRequest(
        source="https://youtube.com/...",
        max_clips=5,
        aspect_ratio="9:16",
        subtitles=True,
    ),
    on_progress=update_progress,
)
```

Starwish dan MyCrew juga menggunakan interface yang sama. Yang berbeda hanya penerjemahan input, output, dan lingkungan eksekusinya.

Sementara autentikasi, subscription, billing, dan kuota menjadi tanggung jawab SaaS.

## 4. Kondisi repository sekarang

Dari pengecekan awal, kita sudah memiliki sebagian fondasinya.

| Modul | Kondisi sekarang |
|---|---|
| `clipping/runner.py` | Sudah memiliki `run_pipeline()` yang bisa digunakan kembali |
| `web/api/config_adapter.py` | Sudah memiliki adapter konfigurasi |
| `web/api/worker.py` | Masih mengatur tahapan pipeline sendiri |
| `starwish/` | Sudah berbagi banyak modul core, tetapi masih memiliki pipeline sendiri |
| `facebook_uploader/` | Sudah independen melalui manifest |
| `youtube_uploader/` | Sudah independen melalui manifest |
| `youtube_tracker/` | Cocok menjadi extension terpisah |

## 5. Arah pengembangan yang saya pahami

Menurut saya, urutan yang paling aman nantinya:

1. Standarisasi interface publik `clipping`.
2. Satukan penggunaan pipeline secara bertahap.
3. Rapikan seluruh integrasi ke dalam `extension/`.
4. Jadikan `clipping` sebagai Python package yang dapat digunakan secara independen.
5. SaaS atau agent baru tinggal menggunakan package tersebut.

**Target akhirnya, satu engine, banyak produk, banyak platform, dan satu tempat pemeliharaan algoritma.**

Saya juga memahami bahwa struktur `extension/` yang kamu usulkan menjadi penyesuaian terhadap rancangan direktori di dokumen.

Untuk sekarang saya baru memahami konsep dan memeriksa implementasi yang ada. Belum ada file atau kode yang saya ubah.

> oke coba km buatkan development plan dalam bentuk md sesuai yg kita bahas tadi dan sesuaikan dengan kondisi codebase sekarang. jangan implementasi dlu

<details><summary>7 previous messages</summary>

> Saya akan buat dokumen Markdown di `docs/plans/` dan pakai `codebase-memory` untuk mengecek jalur pemanggilan, proses packaging, dan tes yang perlu dijaga. Perubahan saya batasi pada dokumen rencana.
>
> Saya menemukan dua hal yang menentukan urutan migrasi. Studio menyimpan hasil per klip agar tetap tersedia saat job dibatalkan, sedangkan Starwish mengemas 12 modul bersama dan mencari `clipping/` lewat lokasi folder. Saya akan masukkan keduanya sebagai syarat kompatibilitas sebelum pemindahan folder.
>
> Saya akan susun rencana dengan dua target awal yang bisa diuji terpisah. Pertama, aplikasi Python lain bisa menjalankan clipping tanpa membawa Web Studio. Kedua, integrasi bisa pindah ke `extension/` sambil mempertahankan perintah lama, format manifest, dan data tracker.
>
> Bagian arsitektur dan struktur folder sudah tertulis. Saya sedang merinci kontrak yang dibutuhkan aplikasi lain, termasuk cara membedakan klip yang berhasil, gagal, atau sudah selesai saat pengguna membatalkan job.
>
> Kontrak usulan sudah mencakup contoh ketika dua dari tiga render berhasil. Studio tetap bisa menampilkan dua klip itu, dan uploader lama tetap membaca manifest yang sama. Saya juga mencatat risiko kunci LiteLLM ikut tersimpan dalam konfigurasi job untuk diperiksa dengan data sintetis.
>
> Urutan migrasi sudah tertulis, mulai dari uploader, lalu tracker, kemudian Starwish. Saya juga memisahkan jalur SaaS dari MyCrew supaya pengembangan SaaS bisa lanjut begitu paket inti siap, meskipun spesifikasi MyCrew belum tersedia.
>
> Draf lengkap sudah ada di `docs/plans/opensource-clipping-development-plan.md`. Saya sudah memeriksa 51 tautan lokal dan 20 rujukan file tes, semuanya ditemukan. Saya akan meninjau ulang isi dan diff terakhir tanpa menjalankan aplikasi atau tes.
</details>

Sudah saya buat development plan dalam bahasa Indonesia, disesuaikan dengan kondisi codebase saat ini.

**[Buka opensource-clipping-development-plan.md](./docs/plans/opensource-clipping-development-plan.md)**

Dokumen mencakup:

- Analisis arsitektur dan implementasi yang sudah tersedia.
- Struktur `extension/uploader/`, `extension/agent/`, dan `extension/other/`.
- Diagram arsitektur Ports and Adapters.
- Rancangan API universal untuk menggunakan `clipping` sebagai Python package.
- Strategi migrasi dengan backward compatibility.
- Roadmap 10 fase hingga SaaS, billing, dan production.
- Checklist pekerjaan, acceptance criteria, pengujian, dan rollback.

Saya juga menyesuaikan rencana Starwish karena implementasinya sudah cukup berkembang. MyCrew tetap menunggu spesifikasi platform.

**Belum ada implementasi.** Hanya satu file Markdown baru yang dibuat. Kode, struktur folder, dan konfigurasi tetap utuh.

> apa bisa run tahap 0? laptop saya pas2 an dan tidak bisa run local llm. mungkin kita skip gitu atau gimana?

<details><summary>5 previous messages</summary>

> Bisa. Saya sarankan tetap menjalankan bagian ringan Tahap 0 dan melewati pengujian yang butuh model asli atau GPU. Saya akan cek dulu tes mana yang aman dijalankan offline, lalu menjalankannya satu per satu tanpa instalasi atau perubahan kode.
>
> Saya pakai lagi `codebase-memory` dan membaca konfigurasi tes langsung. Repo ini sudah memisahkan inferensi vLLM asli dengan penanda `local_llm`. Tes Studio juga memakai direktori sementara untuk data job dan log.
>
> Sebanyak 48 tes Studio lulus. Saya menjalankan tiap kelompok secara bergiliran di salinan sementara, memakai `.venv` yang sudah ada. Dengan cara ini, tes tidak menyentuh file kerja atau data job kamu.
>
> Hasil awalnya 311 tes lulus, 12 gagal, dan 1 dilewati. Delapan kegagalan terkait setelan bawaan notebook Kaggle, dua terkait teks pesan LiteLLM, dan dua karena Pillow belum terpasang. Tidak ada yang gagal karena kapasitas laptop. Saya lanjut cek perilaku runner dan penyimpanan konfigurasi dengan data sintetis saja.
>
> **Temuan penting Tahap 0C** — Saat saya memakai kunci LiteLLM palsu, nilainya ikut muncul di respons API Studio dan file riwayat job. Saya tidak membuka kredensial atau riwayat asli. Sebaiknya hindari memasukkan kunci LiteLLM lewat form job sampai ini diperbaiki, terutama jika Studio dipakai bersama.
</details>

**Bisa, Tahap 0 tidak perlu di-skip.** Saya sudah menjalankan pengujian ringan menggunakan mock, tanpa menjalankan LLM lokal, GPU, atau API berbayar.

### Hasil pengujian

| Modul | Lulus | Gagal | Skip |
|---|---:|---:|---:|
| Studio Backend | 48 | 0 | 0 |
| CLI & Notebook | 72 | 8 | 0 |
| Uploader | 12 | 0 | 0 |
| AI Provider | 59 | 2 | 1 |
| Starwish | 99 | 2 | 0 |
| Studio Frontend | 21 | 0 | 0 |
| **Total** | **311** | **12** | **1** |

Kegagalan berasal dari konfigurasi notebook Kaggle, perbedaan pesan error LiteLLM, dan Pillow yang belum terpasang.

### Status Tahap 0

- ✅ **0A** — Baseline pengujian sudah diperoleh.
- 🟡 **0B** — Tujuh skenario perbandingan runner dan worker sudah diuji sementara. Tes permanen belum ditambahkan.
- ⚠️ **0C** — Ditemukan kunci LiteLLM sintetis ikut tersimpan dalam riwayat job dan dikembalikan melalui API. Perlu diperbaiki sebelum SaaS.

### Strategi pengembangan selanjutnya

| Lingkungan | Penggunaan |
|---|---|
| Laptop kamu | Coding, refactoring, unit test, mock AI, contract test |
| Kaggle | LLM asli, Whisper, GPU, rendering, benchmark |
| Starwish | Pengujian runtime agent sebenarnya |

Dengan pembagian ini, **kita tetap bisa mengembangkan arsitektur sampai tahap packaging menggunakan laptop kamu.**

Belum ada kode yang diubah atau dependensi yang diinstal. Semua pengujian dilakukan di direktori sementara.

> oke lanjut selesaikan tahap 0 dlu, tambahkan test permanen 0B dan perbaiki masalah api key litellm di 0C. update juga progress di md nya. jangan lanjut tahap 1 dlu

<details><summary>5 previous messages</summary>

> Saya akan menyelesaikan Tahap 0 saja. Saya cek dulu alur kunci LiteLLM dari permintaan sampai penyimpanan, lalu tambahkan tes permanen 0B dan 0C, jalankan tes offline, dan perbarui progres di Markdown.
>
> Saya menemukan jalur kedua yang perlu ditutup. Selain tersimpan di riwayat job, kunci LiteLLM juga ditulis ke environment proses yang dipakai bersama. Saya akan meneruskan kunci hanya ke panggilan provider untuk job tersebut dan menguji bahwa job berikutnya tidak mewarisinya. Snapshot lama akan dibersihkan saat Studio memuatnya.
>
> Tes 0B dan tes worker sudah lulus, total 28 tes. Keduanya memakai tiruan yang sama untuk membandingkan hasil. Saya juga memeriksa bahwa kedua uploader hanya memilih klip sukses, meskipun file dari render yang gagal masih ada. Selanjutnya saya akan menguji kebocoran kunci sebelum menerapkan perbaikan 0C.
>
> Enam tes keamanan baru gagal pada kode lama dan lulus setelah perbaikan. Tes itu mencakup respons API, validasi input, penyimpanan, log, dan penggunaan kunci antarjob. Saya akan menambah satu pemeriksaan untuk riwayat lama yang mungkin juga memuat kunci dalam pesan error.
>
> Sebelas tes 0B dan 54 tes Studio sudah lulus, termasuk pembersihan riwayat job yang selesai maupun gagal. Dua tes LiteLLM lama juga sudah saya sesuaikan dengan petunjuk instalasi di repo. Saya sedang mencatat hasil sebelum dan sesudah perubahan di Markdown, termasuk kegagalan lama yang tersisa.
</details>

**Tahap 0 selesai.** Progress 0A, 0B, dan 0C sudah dicentang di [Development Plan](./docs/plans/opensource-clipping-development-plan.md).

| Tahap | Status | Hasil |
|---|---|---|
| 0A | ✅ Selesai | Baseline pengujian terdokumentasi |
| 0B | ✅ Selesai | 11 tes permanen dan contoh manifest sintetis |
| 0C | ✅ Selesai | Perbaikan kebocoran API key dan 7 tes keamanan |

### Hasil pengujian

| | Sebelum | Sesudah |
|---|---:|---:|
| Lulus | 311 | **331** |
| Gagal | 12 | 10 |
| Dilewati | 1 | 1 |

**Seluruh 18 tes baru lulus.** Sepuluh kegagalan lama terkait konfigurasi notebook Kaggle dan dependensi Pillow masih tercatat.

### Perbaikan keamanan LiteLLM

- API key tidak lagi disimpan dalam riwayat job atau dikembalikan melalui respons API.
- Kredensial diisolasi per job.
- Snapshot lama dibersihkan otomatis saat backend dimulai ulang.

Jika sebelumnya pernah menggunakan API key asli melalui Studio, sebaiknya lakukan rotasi kunci tersebut.

Semua pengujian dilakukan secara offline tanpa menjalankan LLM lokal atau GPU.

**Tahap 1 belum dimulai.** Struktur folder dan algoritma clipping tetap dipertahankan.

> oke lanjut tahap 1 dlu sesuai development plan. test nya tetap offline tanpa run local llm ya. update juga progress di md nya, jangan lanjut tahap 2 dlu

<details><summary>20 previous messages</summary>

> Saya akan kerjakan Tahap 1A–1E sesuai rencana, lalu perbarui progres di Markdown. Saya akan pakai `codebase-memory` untuk memeriksa runner dan konfigurasi yang sekarang, dengan tes offline tanpa menjalankan LLM lokal. Migrasi CLI dan Studio tetap di Tahap 2.
>
> Context compaction
>
> Source: automatic
> Status: completed
>
> Saya sudah meninjau runner dan konfigurasi yang dipakai CLI. Saya akan pisahkan pembentukan konfigurasi, tambahkan kontrak dan layanan Python, lalu uji pembatalan setelah klip pertama, pemisahan folder job, dan kompatibilitas runner lama.
>
> <details><summary>Ran a command</summary>
>
> - Ran `Get-Content clipping/engine.py | Select-Object -Skip 316 -First 62; Get-Content web/api/config_adapter.py | Select-Object -First 63; Get-Content clipping/studio/effects.py | Select-Object -First 96; Get-Content clipping/studio/transitions.py | Select-Object -First 24; rg -n 'def normalize_and_validate|rank|clips\[' clipping/metadata.py | Select-Object -First 26; rg -n 'from clipping.config import|import clipping.config' -g '*.py' | Select-Object -First 35; git status --short`
>
> </details>
>
> Saya menemukan beberapa file sementara render masih ditulis di folder aktif. Pengaturan skala video juga disimpan di environment proses. Keduanya bisa terbawa ke job berikutnya, jadi saya akan menanganinya di 1E tanpa memindahkan alur Studio.
>
> <details><summary>Created 2 files, edited 8 files, ran a command</summary>
>
> - Wrote `./clipping/contracts.py` (+177 -0)
> - Ran `rg -n 'base_dir|outputs_dir' web/api/config_adapter.py; Get-Content clipping/studio/core.py | Select-Object -Skip 405 -First 30; rg -n 'ass=|subtitles=|\.replace\(' clipping/studio/core.py | Select-Object -First 35; rg -n 'def |^from |^import ' tests/test_vllm_cli.py | Select-Object -First 46; Get-Content clipping/metadata.py | Select-Object -Skip 260 -First 10; Get-Content tests/test_runner_compatibility.py | Select-Object -Skip 106 -First 63`
> - Wrote `./clipping/config.py` (+7 -3)
> - Wrote `./clipping/render_context.py` (+12 -0)
> - Wrote `./clipping/studio/core.py` (+15 -13)
> - Wrote `./clipping/studio/effects.py` (+3 -2)
> - Wrote `./clipping/studio/transitions.py` (+3 -2)
> - Wrote `./clipping/studio/utils.py` (+4 -1)
> - Wrote `./web/api/config_adapter.py` (+2 -0)
> - Wrote `./web/api/worker.py` (+6 -1)
> - Wrote `./clipping/runner.py` (+77 -20)
>
> </details>
>
> Konfigurasi bersama sudah dipisahkan dan 97 nilai default CLI tetap sama. Runner kini bisa menyimpan manifest setelah setiap klip, lalu memeriksa pembatalan. Saya sedang menguji kompatibilitasnya dengan pemanggil lama sambil menyelesaikan pemetaan hasil ke API Python.
>
> <details><summary>Created 3 files, edited a file, ran 2 commands</summary>
>
> - Ran `$env:PYTHONDONTWRITEBYTECODE = '1'
> $env:PYTHONUTF8 = '1'
> $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
> $env:PYTEST_ADDOPTS = ''
> $env:PYTHON_DOTENV_DISABLED = '1'
> $env:RUN_LOCAL_LLM_TESTS = '0'
> $env:OMP_NUM_THREADS = '1'
> $env:OPENBLAS_NUM_THREADS = '1'
> $env:MKL_NUM_THREADS = '1'
> $env:CUDA_VISIBLE_DEVICES = ''
> $env:HF_HUB_OFFLINE = '1'
> $env:TRANSFORMERS_OFFLINE = '1'
> $env:LITELLM_LOCAL_MODEL_COST_MAP = 'True'
> $env:PYTHONPATH = ''
> $env:PYTHONIOENCODING = 'utf-8'
> @'
> import os, subprocess, sys, tempfile, pathlib, shutil, time, json
> from pathlib import Path
> base=Path.cwd()
> for k in list(os.environ):
>     if k.startswith(("OSC_", "LITELLM_API", "VLLM_", "GOOGLE_", "META_", "GEMINI_", "OPENAI_", "NVIDIA_", "NGROK_", "YOUTUBE_", "PEXELS_")) or k.endswith(("_API_KEY", "_TOKEN")): os.environ.pop(k,None)
> with tempfile.TemporaryDirectory(prefix="osc0-") as tmp:
>     work=Path(tmp)/"src"
>     work.mkdir()
>     for p in subprocess.check_output(["git","ls-files","--cached","--others","--exclude-standard","-z","--","."]).decode().split("\0"):
>         if not p or p.startswith((".env", ".credentials", "outputs/", "uploads/")):continue
>         path=base/p
>         if not path.is_file() or path.is_symlink():continue
>         dest=work/p
>         dest.parent.mkdir(parents=True,exist_ok=True)
>         shutil.copyfile(path,dest)
>     os.environ.update(TMP=tmp,TEMP=tmp,TMPDIR=tmp,OSC_JOB_STORE_PATH=str(Path(tmp)/'jobs.json'),OSC_LOG_DIR=str(Path(tmp)/'logs'))
>     os.chdir(work)
>     try:
>         cmd = [sys.executable, "-B","-m","pytest","-p","no:cacheprovider","-q","-rsf","--tb=short","-m","not local_llm"]+["tests/test_runner_compatibility.py","tests/test_reuse_source_video.py","tests/test_vllm_cli.py","tests/test_worker.py","tests/test_cli_compatibility.py","--disable-warnings"]
>         raise SystemExit(subprocess.run(cmd,timeout=180).returncode)
>     finally:
>         os.chdir(base)
> '@ | & .\.venv\Scripts\python.exe -B -u -`
> - Wrote `./clipping/service.py` (+215 -0)
> - Wrote `./clipping/__init__.py` (+9 -0)
> - Ran `rg -n '__init__|clipping[/"]' starwish/prepare_core.py | Select-Object -First 26; Get-Content wiki/1-Home.md | Select-Object -First 25; rg -n '1A|1B|Tahap 1|tahap 1|0C|Tahap 0|progres' docs/plans/opensource-clipping-development-plan.md | Select-Object -First 28; Get-Content clipping/studio/core.py | Select-Object -First 34; rg -n 'from clipping|import clipping|_load|importlib' tests/test_*.py -g'*core*' | Select-Object -First 8`
> - Wrote `./tests/test_clipping_contracts.py` (+60 -0)
> - Wrote `./tests/test_clipping_service.py` (+243 -0)
>
> </details>
>
> Sebanyak 53 tes awal untuk runner lama, CLI, penggunaan ulang video, dan worker Studio lulus. Saya sekarang menguji API baru dengan sumber dan hasil render tiruan, termasuk file kosong, cache rusak, kegagalan sebagian, dan pembatalan saat klip terakhir selesai.
>
> <details><summary>Edited 8 files, ran 3 commands</summary>
>
> - Ran `rg -n 'ai_run_meta|duration_seconds|token_usage|cost_usd|input_tokens|output_tokens' clipping/providers -g'*.py' | Select-Object -First 46; rg -n 'no_hook|no_karaoke|no_bgm|no_subs|no_broll|\.add_argument' clipping/config.py | Select-Object -First 32; Get-Content clipping/studio/transitions.py | Select-Object -Skip 277 -First 22; git diff --numstat clipping/runner.py`
> - Wrote `./clipping/config.py` (+2 -2)
> - Wrote `./clipping/runner.py` (+2 -0)
> - Wrote `./clipping/service.py` (+26 -10)
> - Wrote `./clipping/studio/core.py` (+1 -1)
> - Wrote `./clipping/studio/transitions.py` (+3 -5)
> - Wrote `./web/api/config_adapter.py` (+3 -0)
> - Ran `Get-Content web/api/routes/files.py | Select-Object -First 81; Get-Content clipping/studio/transitions.py | Select-Object -First 44; rg -n 'clipping\\|clipping/|\bconfig\b' tests/test_cli_compatibility.py | Select-Object -First 13; rg -n 'file_font_thumbnail|folder|\.ttf' clipping/studio/thumbnail.py | Select-Object -First 20; Get-Content clipping/config.py | Select-Object -Skip 833 -First 60; rg -n 'NVIDIA_API_KEY|os\.environ\[|os\.getenv|API_KEY' clipping/providers/gemini.py clipping/providers/nvidia.py`
> - Wrote `./tests/conftest.py` (+1 -0)
> - Wrote `./tests/test_clipping_service.py` (+41 -0)
> - Ran `git diff --check; git diff -- clipping/config.py | Select-Object -Last 128; rg -n 'video_scale_algo' web/api/config_adapter.py; rg -n 'test_\w+' tests/test_vllm_cli.py | Select-Object -Last 5; Get-Content docs/plans/opensource-clipping-development-plan.md | Select-Object -Skip 162 -First 15`
>
> </details>
>
> Tes API baru dan regresi terpilih sudah lulus dalam putaran pertama. Saya sedang menjalankan ulang kelompok tes Tahap 0 secara bergiliran agar ringan di laptop, lalu membandingkan hasilnya dengan 10 kegagalan yang sudah tercatat sebelumnya.
>
> <details><summary>Edited 3 files</summary>
>
> - Wrote `./CHANGELOG.md` (+2 -0)
> - Wrote `./README.md` (+30 -0)
> - Wrote `./wiki/1-Home.md` (+9 -0)
>
> </details>
>
> Semua 49 tes baru untuk kontrak dan layanan Python lulus. Tes notebook masih menemukan delapan kegagalan lama pada nilai `START_LOCAL_VLLM`. Saya membiarkan notebook tetap seperti semula dan sedang menyelesaikan pengecekan Starwish serta dokumentasi.
>
> Tiga tes Starwish menemukan ketidaksesuaian checksum setelah `config.py` berubah. Saya sudah memeriksa revisi Git yang dipakai installer dan semua 11 checksum cocok. Saya akan menyesuaikan tes agar memeriksa revisi tersebut secara offline, sekaligus memastikan konfigurasi yang dipakai Starwish tetap kompatibel.
>
> <details><summary>Edited a file, ran 2 commands</summary>
>
> - Ran `rg -n 'config\.' starwish/opensource-clipping/kinetic.py; git ls-files starwish/opensource-clipping/clipping_core.sha256; git log --max-count=1 --format=%h ef8567dc4a0e03f31e940dc8159d097f9064e188`
> - Wrote `./tests/test_starwish_studio_core.py` (+37 -1)
> - Ran `Get-Content .gitignore | Select-Object -First 35; git ls-files -- work; if (Test-Path -LiteralPath .\work) {Get-Item -LiteralPath .\work | Select-Object -Property FullName,Attributes}`
>
> </details>
>
> Ketiga profil Starwish sudah lulus uji impor. Tes tambahan juga memastikan pengaturan subtitle dan Whisper tetap sama dengan revisi yang dipakai installer. Saya sedang menjalankan ulang kelompok Starwish lengkap dan memeriksa tautan serta contoh kode di Markdown.
>
> <details><summary>Edited 2 files</summary>
>
> - Wrote `./.gitignore` (+1 -0)
> - Wrote `./docs/plans/opensource-clipping-development-plan.md` (+17 -2)
>
> </details>
>
> Saat tes paket Starwish berjalan, pengaturan Git lokal sempat menunjuk ke salinan sementara. Saya sudah memulihkannya dan memeriksa bahwa cabang, commit, serta daftar perubahan masih sesuai. Pengujian ulang kini memakai repositori sementara dengan konfigurasi Git sendiri.
>
> Saya sudah memeriksa 82 tautan di development plan dan memastikan semua kotak Tahap 2 tetap kosong. Saya juga menguji contoh pemanggilan dari README dan development plan dengan jaringan diblokir dan komponen media tiruan.
>
> <details><summary>Edited a file, ran a command</summary>
>
> - Ran `$env:PYTHONDONTWRITEBYTECODE = '1'
> $env:PYTHONUTF8 = '1'
> $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
> $env:PYTEST_ADDOPTS = ''
> $env:PYTHON_DOTENV_DISABLED = '1'
> $env:RUN_LOCAL_LLM_TESTS = '0'
> $env:OMP_NUM_THREADS = '1'
> $env:OPENBLAS_NUM_THREADS = '1'
> $env:MKL_NUM_THREADS = '1'
> $env:CUDA_VISIBLE_DEVICES = ''
> $env:HF_HUB_OFFLINE = '1'
> $env:TRANSFORMERS_OFFLINE = '1'
> $env:LITELLM_LOCAL_MODEL_COST_MAP = 'True'
> $env:PYTHONPATH = ''
> $env:PYTHONIOENCODING = 'utf-8'
> @'
> import os, subprocess, sys, tempfile, pathlib, shutil, time, json
> from pathlib import Path
> base=Path.cwd()
> for k in list(os.environ):
>     if k.startswith(("OSC_", "LITELLM_API", "VLLM_", "GOOGLE_", "META_", "GEMINI_", "OPENAI_", "NVIDIA_", "NGROK_", "YOUTUBE_", "PEXELS_")) or k.endswith(("_API_KEY", "_TOKEN")): os.environ.pop(k,None)
> with tempfile.TemporaryDirectory(prefix="osc0-") as tmp:
>     work=Path(tmp)/"src"
>     work.mkdir()
>     for p in subprocess.check_output(["git","ls-files","--cached","--others","--exclude-standard","-z","--","."]).decode().split("\0"):
>         if not p or p.startswith((".env", ".credentials", "outputs/", "uploads/")):continue
>         path=base/p
>         if not path.is_file() or path.is_symlink():continue
>         dest=work/p
>         dest.parent.mkdir(parents=True,exist_ok=True)
>         shutil.copyfile(path,dest)
>     os.environ.update(TMP=tmp,TEMP=tmp,TMPDIR=tmp,OSC_JOB_STORE_PATH=str(Path(tmp)/'jobs.json'),OSC_LOG_DIR=str(Path(tmp)/'logs'))
>     os.chdir(work)
>     try:
>         snippets=[]
>         import re
>         for path in ["README.md","docs/plans/opensource-clipping-development-plan.md"]:
>             text=Path(path).read_text(encoding="utf-8")
>             blocks=re.findall(r"~~~python\n(.*?)~~~",text.replace(chr(96)*3,"~~~"),re.S)
>             api=[block for block in blocks if "ClippingEngine().run(" in block]
>             assert len(api)==1
>             snippets.append(api[0])
>         import textwrap
>         Path("tests/test_documented_examples.py").write_text(textwrap.dedent('''
>         import pytest
>         import socket
>         from pathlib import Path
>         
>         @pytest.mark.parametrize("snippet", '''+repr(snippets)+''')
>         def test_sample(pipeline, snippet, monkeypatch, tmp_path):
>             def offline(*args, **kwargs):
>                 pytest.fail("Network forbidden")
>             monkeypatch.setattr(socket.socket, "connect", offline)
>             monkeypatch.setattr(socket, "create_connection", offline)
>             monkeypatch.setenv("GOOGLE_API_KEY", "synthetic")
>             monkeypatch.chdir(tmp_path)
>             namespace={}
>             exec(snippet,namespace)
>             result=namespace["result"]
>             assert result.status=="completed"
>             assert len(result.clips)==1
>             assert Path(result.manifest_path).is_relative_to(tmp_path/"work")
>         '''),encoding="utf-8")
>         cmd=[sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider","-m","not local_llm","--disable-warnings","--tb=short","tests/test_documented_examples.py"]
>         raise SystemExit(subprocess.run(cmd,timeout=90).returncode)
>     finally:
>         os.chdir(base)
> '@ | & .\.venv\Scripts\python.exe -B -u -`
> - Wrote `./docs/plans/opensource-clipping-development-plan.md` (+3 -1)
>
> </details>
</details>

**Tahap 1A–1E selesai.** Progres sudah diperbarui di [Development Plan](./docs/plans/opensource-clipping-development-plan.md).

Yang sudah tersedia:

- API Python melalui `ClippingEngine`, `ClipRequest`, dan `ExecutionContext`.
- Konfigurasi tanpa ketergantungan pada parsing CLI.
- Progres, pembatalan, penyimpanan per klip, dan hasil parsial.
- Isolasi folder dan konfigurasi per job.
- Kompatibilitas runner lama tetap terjaga.

**Hasil pengujian offline**

| Hasil | Jumlah |
|---|---:|
| Lulus | 401 |
| Gagal | 10 |
| Dilewati | 2 |

Seluruh **49 tes API baru lulus**. Sepuluh kegagalan lama berasal dari konfigurasi notebook dan Pillow yang belum terpasang. Dua tes dilewati karena LiteLLM SDK dan FFmpeg belum tersedia.

Pengujian dilakukan tanpa menjalankan LLM lokal, GPU, atau API berbayar. Render video sungguhan belum diuji. Konfigurasi Git yang sempat berubah selama pengujian sudah dipulihkan dan diverifikasi.

**Tahap 2 belum dimulai.** Perubahan juga belum di-commit.
