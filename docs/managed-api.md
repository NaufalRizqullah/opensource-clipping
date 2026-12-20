# Backend clipping terkelola v1

API ini menerima MP4, mengantrekan pekerjaan, lalu memberi pemiliknya akses ke progres dan hasil. Aplikasi FastAPI ada di [web/api/managed/](../web/api/managed/app.py). Gunakan proses terpisah dari Studio. Klien Studio lama tetap memakai `web.api.app:app` dan `/api/jobs`.

Server yang sama menyajikan [Studio terkelola](managed-studio.md) di `/studio/`. Halaman utama mengarah ke sana. Gunakan origin khusus untuk layanan ini.

## Menjalankan satu server

Gunakan checkout ini dengan dependensi [runtime](packaging.md), FastAPI, Pydantic 2, Uvicorn dan HTTPX seperti pada [requirements.txt](../requirements.txt). FFmpeg dan FFprobe harus ada di PATH. Server yang benar-benar memproses video juga memerlukan konfigurasi provider, model transkripsi dan aset renderer. Mengimpor aplikasi atau membuka dokumentasi API tidak memulai inferensi.

Contoh PowerShell berikut membuat dua identitas sementara. Nilai token hanya berlaku untuk proses yang menerima konfigurasi ini. Untuk melanjutkan job setelah restart, gunakan kembali direktori data dan nama pemilik yang sama. Simpan token di pengelola rahasia operator. Jangan memasukkan token ke repository, URL atau kode frontend publik.

```powershell
$env:OSC_MANAGED_ROOT = Join-Path $env:LOCALAPPDATA "OpenSourceClipping"
$alice = python -c "import secrets; print(secrets.token_urlsafe(32))"
$bob = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:OSC_MANAGED_TOKENS = @{alice=$alice; bob=$bob} | ConvertTo-Json -Compress
python -m uvicorn web.api.managed.app:create_app --factory --workers 1 --host 127.0.0.1 --port 8010
```

Gunakan satu worker dengan disk lokal. Beri akun proses hak akses eksklusif ke direktori tersebut, termasuk ACL pada Windows. Direktori `managed-v1/` di dalamnya berisi database SQLite, pengunci worker, sumber, area kerja dan hasil. Jangan sajikan direktori ini melalui static server. Gunakan TLS jika lalu lintas keluar dari mesin lokal. Batasi akses jaringan proses dan gunakan sumber yang berhak Anda proses.

| Variabel server | Arti |
| --- | --- |
| `OSC_MANAGED_ROOT` | Wajib berupa path absolut privat di luar folder publik. |
| `OSC_MANAGED_TOKENS` | Wajib berupa objek JSON dari nama pemilik tetap ke token unik 32–256 karakter ASCII tanpa spasi. Mengganti token dengan nama yang sama mempertahankan kepemilikan job. Jangan memberikan nama lama kepada akun lain. |
| `OSC_MANAGED_PROVIDER` | Provider yang dipilih operator. Default `gemini`. Sediakan kunci yang sesuai melalui environment server. |
| `OSC_MANAGED_URLS` | Opsional. Contoh `{"alice":["https://media.example.org/approved.mp4"]}`. Daftar URL HTTPS langsung per pemilik, dicocokkan persis. Default kosong. Hanya izinkan server media tepercaya. Redirect dan halaman platform tidak didukung. SQLite menyimpan hash URL. Pencabutan izin juga berlaku pada job yang belum mengambil sumber. |
| `OSC_MANAGED_LIMITS` | Opsional. Objek JSON berisi sebagian atau semua batas di bawah. Gunakan bilangan bulat positif. |
| `OSC_MANAGED_SANDBOX` | Opsional. [Aturan kredit uji, akses dan biaya simulasi](managed-billing.md). Gunakan direktori data uji tersendiri. |

| Batas | Default | Penerapan |
| --- | ---: | --- |
| `max_bytes` | 536870912 | 512 MiB per sumber saat menerima byte dan sebelum pemrosesan |
| `max_seconds` | 3600 | Durasi maksimum berkas dan trek video yang diperiksa FFprobe |
| `max_clips` | 7 | Batas opsi pengguna dan jumlah hasil. Permintaan tanpa opsi menghasilkan maksimal satu klip |
| `parallel_uploads` | 1 | Unggahan dan pemeriksaan awal yang bisa berjalan sekaligus |
| `per_owner`, `capacity` | 2, 16 | Job antre dan berjalan per pemilik dan untuk seluruh server |
| `daily_jobs` | 10 | Job baru yang diterima per akun per hari UTC melalui browser maupun token API. Pembatalan dan penghapusan tidak mengembalikan jatah. Pengiriman ulang idempoten dan retry worker tidak menambah hitungan |
| `attempts` | 2 | Jumlah percobaan total untuk gangguan sementara sebelum analisis |
| `retention` | 86400 | Detik sejak sumber didaftarkan atau sejak job mencapai status akhir |

## Kontrak HTTP

Klien API mengirim `Authorization: Bearer <token>` pada semua permintaan data, termasuk unduhan. Studio memakai cookie sesi setelah login. Skema masukan tersedia di `/docs`. Semua referensi hasil relatif terhadap origin server.

| Metode dan path | Respons |
| --- | --- |
| `POST /api/v1/session` | Tukar token Bearer dengan cookie sesi. Respons mencakup pemilik, nonce sesi, kuota dan batas media. |
| `GET /api/v1/session` | Pulihkan sesi browser aktif. Permintaan dengan cookie yang mengubah data wajib menyertakan nilai `nonce` di header `X-Studio-Session`. |
| `DELETE /api/v1/session` | Cabut sesi saat ini dan hapus cookie. |
| `GET /api/v1/jobs` | Daftar job milik akun, terbaru lebih dahulu, beserta `has_more` dan `quota`. Parameter `limit` 1–100, default 20, dan `offset` mulai dari 0. |
| `POST /api/v1/uploads` | Kirim byte MP4 mentah dengan `Content-Type: video/mp4`. HTTP 201 memberi `upload_id`. Nama file klien tidak digunakan. |
| `POST /api/v1/jobs` | Kirim JSON dan header wajib `Idempotency-Key` berisi 1–128 huruf atau angka ASCII, tanda hubung, garis bawah atau titik. HTTP 202 memberi `id` dan `status_url`. |
| `GET /api/v1/jobs/{id}` | Status, versi core, percobaan, progres, kode error, waktu kedaluwarsa Unix dan daftar klip. Poll setiap beberapa detik. |
| `GET /api/v1/jobs/{id}/usage` | Penggunaan, event kredit dan estimasi biaya simulasi job milik akun. Menghasilkan 404 bila job berada di luar sandbox atau tidak tersedia. |
| `POST /api/v1/jobs/{id}/cancel` | Job antre langsung batal. Untuk job berjalan, periksa `cancel_requested` hingga core berhenti pada batas tahap yang aman. Klip yang sudah selesai tetap dapat diambil. |
| `GET /api/v1/jobs/{id}/clips/{rank}/{kind}` | Gunakan referensi pada `clips[].artifacts` untuk `video`, `thumbnail` dan `subtitle`. Tambahkan `?preview=true` untuk pemutaran MP4 dengan dukungan HTTP Range. |
| `DELETE /api/v1/jobs/{id}` | HTTP 204 untuk job terminal. Hasil langsung tidak dapat diakses. Sumber upload yang bisa dipakai ulang punya masa simpan sendiri. |

Contoh dari proses klien dengan variabel `OSC_CLIENT_TOKEN` milik satu pengguna dan MP4 lokal. Menjalankan contoh dengan server sungguhan dapat memakai kuota provider. Untuk pengujian tanpa model gunakan perintah pytest di bawah.

```python
import os
from pathlib import Path
import time
from uuid import uuid4

import httpx

headers = {"Authorization": "Bearer " + os.environ["OSC_CLIENT_TOKEN"]}
with httpx.Client(base_url="http://127.0.0.1:8010", headers=headers, timeout=60) as api:
    with Path("input.mp4").open("rb") as video:
        source = api.post("/api/v1/uploads", content=video, headers={"Content-Type": "video/mp4"})
    source.raise_for_status()
    payload = {"upload_id": source.json()["upload_id"], "max_clips": 2}
    key = uuid4().hex  # Simpan bersama payload untuk mengulang POST yang terputus.
    response = api.post("/api/v1/jobs", json=payload, headers={"Idempotency-Key": key})
    response.raise_for_status()
    status_url = response.json()["status_url"]
    while True:
        job = api.get(status_url).raise_for_status().json()
        print(job["status"], job["progress"], job["error"])
        if job["status"] not in ("queued", "running"):
            break
        time.sleep(2)
    for clip in job["clips"]:
        with api.stream("GET", clip["artifacts"]["video"]) as result:
            result.raise_for_status()
            with Path(f"{job['id']}-{clip['rank']}.mp4").open("xb") as out:
                for chunk in result.iter_bytes():
                    out.write(chunk)
```

Pilih tepat satu dari `upload_id` atau `url`. Opsi lainnya adalah `max_clips`, `aspect_ratio`, `subtitles`, `use_hook_glitch`, `use_auto_bgm`, `use_broll` dan `use_karaoke_effect`. Path, akun, kredensial, endpoint provider dan opsi lain ditolak. Status akhir dapat berupa `completed`, `partial`, `cancelled` atau `failed`. Periksa daftar klip juga pada status parsial atau batal.

Tanpa token valid, API mengembalikan 401. URL di luar izin menghasilkan 403. Job, upload atau hasil milik orang lain menghasilkan 404. Job aktif tidak bisa dihapus dan menghasilkan 409. Kunci sama dengan opsi berbeda menghasilkan 409. Sumber yang melebihi batas menghasilkan 413 saat upload. Untuk URL, validasi berkas berlangsung di worker sehingga kesalahan dicatat pada job. Masukan yang tidak sesuai skema menghasilkan 422. Kapasitas penuh menghasilkan 429.

## Penyimpanan dan pemulihan

- [Store](../web/api/managed/store.py) menyimpan job dan status antre dalam satu transaksi. Kunci idempotensi berlaku per pemilik selama job tersimpan. Secara default kunci dapat dipakai kembali setelah pembersihan. Sandbox tetap menyimpan hash kunci untuk mencegah debit kedua setelah penghapusan.
- [Worker](../web/api/managed/worker.py) mengunci satu proses dan memanggil `ClippingEngine.run()` sekali per percobaan. Sebelum mulai mengambil job, worker menolak startup bila versi core berbeda dengan versi yang tersimpan pada job antre atau berjalan. Antrean dan reservasi tetap tersedia untuk versi asal. Selesaikan antrean sebelum memperbarui versi.
- [Pengelolaan media](../web/api/managed/media.py) memeriksa video dengan FFprobe dan menyalin hanya artefak yang valid. Direktori pengiriman beserta indeksnya dipindahkan secara atomik pada volume yang sama sebelum transaksi status akhir. Setelah restart, worker memakai indeks tersebut atau manifest inkremental dari core. Jika belum ada penanda final, hasil yang berhasil diselamatkan dilaporkan sebagai `partial`.
- Gangguan sementara yang terdeteksi sebelum analisis dapat diulang dalam direktori baru. Setelah masuk tahap analisis, job yang terputus tanpa hasil mendapat `WORKER_INTERRUPTED`. Ini menghindari pemanggilan ulang provider ketika pemakaian sebelumnya belum pasti. Backend tidak menjalankan uploader atau penagihan uang asli.
- File percobaan dibersihkan setelah penyimpanan status. Sumber kedaluwarsa dipertahankan selama masih dipakai job aktif. Pembersihan dilakukan saat server mulai dan di antara job, dengan interval sekitar 30 detik saat idle. API menolak akses sejak waktu kedaluwarsa meskipun penghapusan fisik masih menunggu.
- [Panduan operasi](managed-operations.md) memuat perintah lokal `trace`, `backup` dan `restore`. Tabel `job_attempts` ditambahkan saat startup. Detail waktu antre, tahap dan RSS dibersihkan bersama job. Cadangan mencakup SQLite serta sumber dan hasil terdaftar. Pulihkan hanya ke direktori baru dan cocokkan perubahan sejak cadangan terakhir sebelum membuka akses.
- Pengujian meliputi satu mesin dengan disk lokal, simulasi penghentian proses dan pemulihan database yang rusak dari salinan terverifikasi. Failover lintas server, kehilangan perubahan setelah pencadangan dan transaksi provider eksternal belum tercakup.

## Tes offline

Dengan [dependensi tes](../requirements/requirements-test.txt), FFmpeg dan FFprobe di PATH, jalankan dari root.

```sh
python -m pytest -q -m "not local_llm" tests/test_managed.py tests/test_managed_ops.py tests/test_jobs.py tests/test_store.py tests/test_worker.py
```

[Tes terkelola](../tests/test_managed.py) menggunakan dua identitas fiktif, SQLite sementara, FastAPI TestClient dan HTTPX MockTransport. Tes MP4 memakai FFmpeg CPU untuk menghasilkan video sintetis dan memotong satu detik. Transkripsi dan pilihan highlight diganti data uji. Tidak perlu server LLM, token asli, akun platform atau akses internet.
