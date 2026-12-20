# Kontrak Python Starwish

Starwish memakai tipe Python v1 dari [clipping/contracts.py](../../../clipping/contracts.py). [Builder](prepare_core.py) menyalin modul itu dari sumber yang sama dengan wheel dan menghasilkan checksum SHA-256. Ketiga profil membawa 12 modul media bersama dan satu modul kontrak. Installer memeriksa checksum sebelum memasang modul di workspace.

## Alur permintaan

[Harness](opensource-clipping/harness.py) memvalidasi parameter platform, memilih provider, memanggil tool pengunduh bila perlu dan menetapkan batas waktu. Setelah akuisisi, [workspace](opensource-clipping/workspace_job.py) bekerja dengan satu MP4 lokal. [Adapter](opensource-clipping/agent_adapter.py) menerjemahkan opsi media yang didukung ke `ClipRequest`. Metadata tetap mencatat platform asal. URL privat, token, provider dan parameter RPC tetap di luar request.

| Permintaan | Perilaku di workspace |
| --- | --- |
| Otomatis | `clips` bernilai 1–30, default 1, menjadi `max_clips`. Pemilihan highlight memakai transkrip beserta batas waktu dan kuota panggilan. |
| Manual | `ranges` berisi 1–3 interval menurut urutan pengguna. Jumlah interval menjadi `max_clips`. Rentang, judul dan gaya per klip tetap di Starwish. Mode manual melewati pemilih highlight. |
| `reuse` | [Replay](opensource-clipping/reuse.py) memvalidasi MP4 asli, `metadata.json` dan `transcript.json` sebelum memulai render. Opsi visual dapat berbeda per klip. Urutan, rentang sumber dan transkrip yang disimpan tetap dipakai. |

Rasio, mode subtitle, karaoke, B-roll, hook, musik dan pilihan scaler eksplisit dipetakan ke opsi bersama. Starwish mempertahankan pengaturan khusus seperti scaler `auto`, rentang manual, detail efek, penyelarasan caption dan batas waktu. Sesudah sumber tersedia, menjalankan `ClippingEngine.run()` lagi akan mengulang pekerjaan dan menghilangkan sebagian informasi penyuntingan. Oleh sebab itu ketiga profil menggunakan kontrak ringan dan renderer workspace yang sudah ada.

## Memakai hasil dari Python

Contoh ini berjalan di lingkungan workspace dengan modul yang sudah disiapkan dan dependensi media yang sesuai. Siapkan satu MP4 berizin di `incoming/`. Pemrosesan nyata dapat memerlukan transkripsi. Gunakan tes di bawah untuk pemeriksaan tanpa model.

```python
from pathlib import Path
from workspace_job import run

result = run(
    Path("incoming"), Path("output"),
    {"video_id": None, "ranges": [{"start": 1, "end": 21}]},
    job_id="manual-01",
)
for clip in result.clips:
    if "archive" in clip.artifacts:
        print(clip.artifacts["archive"], clip.artifacts["video_member"])
    else:
        print(clip.artifacts["video"])
```

`run` menerima payload internal yang sudah melewati harness. Jalur lama `run_job` tetap tersedia. Pada checkout gunakan direktori agen dan root repository di jalur import Python. Saat terpasang di workspace, modul `contracts.py` dimuat dari paket lokal. Kode pemanggil dapat menangkap `ClipError` dari modul kontrak yang sesuai.

- `ClipResult.manifest_path` menunjuk ke `metadata.json`. `start_time` dan `end_time` merupakan waktu di video asli. `duration_seconds` adalah durasi hasil render.
- Peringkat 1–3 menyediakan path video dan JPEG serta SRT bila tersedia. Mulai peringkat 4, `archive` menunjuk `clips_extra.zip`. Kunci `video_member`, `thumbnail_member` dan bila ada `subtitle_member` menyimpan nama anggota ZIP. Adapter memeriksa nama dan ukuran anggota tanpa mengekstraknya.
- Bila batas waktu, disk, ukuran berkas atau kuota menghentikan batch setelah ada klip yang selesai, statusnya `partial` dengan alasan di `warnings`. Jika kandidat layak lebih sedikit dari permintaan, hasil yang selesai tetap `completed` dengan peringatan. Manifest asli tetap menjadi sumber untuk replay.
- Kegagalan input, sumber, transkripsi, analisis, render dan verifikasi hasil menjadi `ClipError` dengan kode dan tahap. Pesan umum menjaga detail internal dan kredensial tetap privat. File hasil, tanda selesai workspace dan format metadata Starwish tetap kompatibel.

## Uji lokal tanpa LLM

Jalankan dari root repository dengan dependensi tes, FFmpeg berfitur libx264 dan AAC, serta FFprobe di PATH. Tes menggunakan provider dan transkrip tiruan. Tes video dilewati jika peralatan media tidak tersedia.

```sh
python -m pytest -q -m "not local_llm" tests/test_starwish_adapter.py tests/test_starwish_batch.py tests/test_starwish_reuse.py tests/test_starwish_studio_core.py
python extension/agent/starwish/benchmark_profiles.py
```

[Pengukuran profil](benchmark_profiles.py) menjalankan setiap builder di proses terpisah, memverifikasi isi paket dan menghapus paket sementara. Waktu mencakup pembuatan paket dan pemeriksaan lokal, memori adalah puncak penggunaan RAM proses builder, dan ukuran adalah jumlah byte file paket. Instalasi dependensi Linux, pemuatan model, memori GPU dan biaya marketplace memerlukan pengukuran terpisah.

| Profil | Perbedaan dependensi |
| --- | --- |
| `manual` | Workspace render dan Whisper. Paket ini tidak membawa installer Qwen. |
| `full` | Menambah installer Qwen, llama.cpp dan alur pemilihan highlight. |
| `providers` | Mempertahankan profil full dan menambah konfigurasi rute. Contoh pengukuran mengaktifkan LiteLLM dengan nama model tiruan agar dependensi opsional ikut terhitung. |

Ketiga paket tetap membutuhkan tool unduh dan dependensi runtime sesuai manifest masing-masing. [Development plan](../../../docs/plans/opensource-clipping-development-plan.md#tahap-5--hubungkan-agent-melalui-batas-yang-sama) memisahkan hasil pengukuran lokal dari verifikasi platform.
