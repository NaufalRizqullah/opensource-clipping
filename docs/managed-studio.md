# Studio terkelola

Studio terkelola menjalankan alur dari sumber video sampai unduhan di browser. Antarmuka ini berbahasa Indonesia. [Halaman Studio](../web/studio/index.html) dilayani oleh [API terkelola v1](managed-api.md) pada origin yang sama. Studio lama di GitHub Pages tetap terhubung ke backend Studio lama.

## Mulai menggunakan Studio

1. Jalankan server dengan [konfigurasi operator](managed-api.md#menjalankan-satu-server). Untuk contoh lokal, buka [Studio di komputer ini](http://127.0.0.1:8010/studio/) selama server aktif. Gunakan profil browser terpisah untuk dua akun yang aktif bersamaan.
2. Masuk dengan kunci akses pribadi dari pengelola. Pada contoh PowerShell lokal, nilai `$alice` dan `$bob` adalah dua kunci yang berbeda. Operator harus memberikan kunci masing-masing lewat jalur privat. Pengguna tidak memerlukan kunci provider atau akses ke disk server.
3. Pilih **Unggah** untuk MP4 atau **URL** untuk tautan HTTPS langsung yang sudah diizinkan bagi akun tersebut. Pengunduhan sumber URL dilakukan server. Tautan halaman YouTube dan pengalihan URL tidak didukung.
4. Pilih jumlah klip maksimal, rasio dan subtitle. Efek karaoke mengikuti pilihan subtitle. Musik latar, B-roll dan efek glitch tersedia di **Pengaturan tambahan**.
5. Tekan **Buat klip**. Server mengembalikan ID sebelum render selesai. Pantau tahap dan persentase proses, atau pilih **Batalkan**. Pembatalan berlaku saat worker mencapai batas aman berikutnya.
6. Buka job di **Riwayat** untuk memutar hasil atau mengunduh MP4, subtitle dan thumbnail yang tersedia. Sebagian hasil mungkin sudah ada saat pemrosesan dibatalkan atau terganggu. **Hapus job** menghapus hasil job terminal. Sumber upload mengikuti masa simpannya sendiri.
7. Gunakan **Keluar** setelah selesai, khususnya pada perangkat bersama.

## Akun, riwayat dan kuota

Jika pengelola mengaktifkan [sandbox kredit](managed-billing.md), kartu kuota menampilkan saldo tersedia, ditahan dan terpakai. Job yang gagal atau dibatalkan mengembalikan kredit uji sepenuhnya. Jatah harian untuk job yang sudah diterima tetap dihitung. Akun khusus marketplace tidak dapat masuk ke Studio.

Form unggah menampilkan batas durasi akun saat sandbox aktif. Tanpa sandbox, Studio memakai batas server. Batas yang bukan kelipatan satu menit ditampilkan dalam detik. Misalnya, batas 90 detik tetap ditulis 90 detik walaupun reservasi untuk URL membutuhkan dua kredit.

- [Login](../web/api/managed/sessions.py) menukar token operator dengan cookie sesi acak `HttpOnly` dan `SameSite=Strict`. Kunci akses tidak ditulis ke URL, localStorage atau sessionStorage. Gunakan HTTPS dan origin khusus di luar loopback. Cookie memiliki atribut `Secure` pada HTTPS.
- Sesi berlaku delapan jam, maksimal lima sesi aktif per akun. Login keenam menggantikan sesi terlama. Keluar mencabut sesi browser tersebut. Restart server mengakhiri semua sesi. Login kembali dengan identitas yang sama untuk membuka riwayat yang masih tersimpan.
- [Penyimpanan server](../web/api/managed/store.py) menghitung **10 job baru per akun per hari** secara default. Kuota kembali tersedia setiap pukul 00.00 UTC. Studio menampilkan waktu pengaturan ulang dalam zona waktu perangkat. Atur `daily_jobs` dalam JSON `OSC_MANAGED_LIMITS` untuk mengubah batas. Contoh berikut juga membatasi jumlah klip per job.

```powershell
$env:OSC_MANAGED_LIMITS = '{"daily_jobs":5,"max_clips":3}'
```

- Kuota berlaku bersama untuk browser dan klien Bearer. Satu penerimaan job memakai satu jatah. Permintaan yang ditolak, pengiriman ulang dengan kunci dan payload identik selama job tersimpan, serta retry worker tidak dihitung lagi. Job yang gagal, dibatalkan atau dihapus tetap dihitung sampai pergantian hari. Batas job aktif dan masa simpan tetap berlaku terpisah.
- Riwayat mengikuti retensi job, default 24 jam sejak status akhir. Waktu pembuatan, awal proses dan akhir direkam sebagai waktu Unix. Job yang sudah ada sebelum migrasi menggunakan waktu penjadwalan sebagai perkiraan waktu pembuatan. Waktu awal dan akhir yang tidak diketahui tetap kosong. Penghitungan kuota dimulai saat fitur aktif.

## Integrasi dan pengoperasian

[Klien browser](../web/studio/studio.js) memakai endpoint upload, job, pembatalan dan artefak dari Tahap 6. Progres memakai [komponen yang sama](studio/job-ui.js) dengan [Studio lama](studio/job.html). Video diputar melalui permintaan HTTP Range yang memeriksa pemilik. Server menangani semua pemrosesan media melalui `ClippingEngine.run()`. Tidak ada penerbitan otomatis atau transaksi uang asli.

Saat menjalankan dari wheel, sertakan aplikasi web secara terpisah. Siapkan folder kerja di luar checkout agar import Python memakai wheel terpasang. Salin hanya `web/__init__.py`, `web/api/__init__.py`, `web/api/managed/`, `web/studio/`, `docs/studio/studio.css` dan `docs/studio/job-ui.js` dengan struktur yang sama. Siapkan dependensi FastAPI, Pydantic 2, HTTPX dan Uvicorn di lingkungan aplikasi. Untuk pemrosesan sungguhan gunakan [profil runtime](packaging.md) dengan aset dan provider yang sesuai.

### Uji versi dan pemulihan

1. Siapkan lingkungan terpisah untuk wheel kandidat dan wheel sebelumnya. Periksa lokasi modul dengan `python -c "import clipping; print(clipping.__file__, clipping.__version__)"` dari folder aplikasi di luar checkout. Gunakan root data uji terpisah untuk tiap percobaan.
2. Jalankan uji browser di kedua lingkungan dengan aplikasi web yang sama. Pastikan kedua akun dapat mengunduh hasil, sesi lama ditolak dan tidak ada pemanggilan provider sungguhan. Hasil percobaan dicatat di [development plan](plans/opensource-clipping-development-plan.md#tahap-7--saas-pertama).
3. Sebelum mengganti versi server aktif, hentikan penerimaan baru, selesaikan antrean dan hentikan worker. Cadangkan direktori privat termasuk SQLite dan berkas media sebagai satu kesatuan. Jalankan hanya satu worker untuk satu root. Worker menolak job antre yang versi core-nya berbeda.
4. Jika kandidat bermasalah, hentikan proses kandidat lalu gunakan kembali lingkungan wheel sebelumnya. Pulihkan cadangan yang cocok bila skema atau isi penyimpanan tidak kompatibel. Uji ulang login, riwayat dan unduhan. Pengujian lokal di sini tidak memindahkan job aktif antarversi dan tidak menguji pemulihan disk produksi.

### Uji offline

Tes API membutuhkan [dependensi pengujian](../requirements/requirements-test.txt). Tes browser tambahan membutuhkan dependensi wheel `[render]`, Node.js dengan modul `playwright` yang dapat dimuat, browser Chromium yang sudah terpasang, serta FFmpeg dan FFprobe di PATH. Contoh menggunakan Edge yang sudah terpasang. Jalankan dari checkout untuk pengujian biasa atau salin dua file tes browser ke folder `tests/` aplikasi terisolasi untuk memeriksa wheel.

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$env:PYTHON_DOTENV_DISABLED = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:UV_OFFLINE = "1"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python -m pytest -q -m "not local_llm" tests/test_managed.py tests/test_managed_studio.py
node --test tests/studio.test.cjs

$env:OSC_TEST_BROWSER_CHANNEL = "msedge"
$env:OSC_TEST_STUDIO_BROWSER = "1"
python -m pytest -q -s -m "not local_llm" tests/test_managed_studio.py::test_two_account_browser_pilot
```

[Pytest](../tests/test_managed_studio.py) membuat server loopback sementara dan video sintetis tiga detik dengan audio. [Playwright](../tests/managed-studio.cjs) menguji login, batas unggah dua menit untuk Alice dan 90 detik untuk Bob, upload dan URL tiruan, pemutaran, unduhan, riwayat setelah reload, serta logout. Renderer CPU memotong dua detik video. Transkripsi, analisis, deteksi wajah dan pengambilan aset model diganti untuk pengujian. Tidak diperlukan LLM lokal atau akun platform. Waktu proses uji ini tidak mewakili performa video panjang atau biaya produksi.
