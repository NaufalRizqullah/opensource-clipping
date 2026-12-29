# Editor klip web di Docker

Buka [OSC Web lokal](http://127.0.0.1:5173) setelah kedua layanan aktif. Paket CPU ini menjalankan editor, FFmpeg, libass, font, worker JASSUB dan berkas WASM dari mesin lokal. Tidak diperlukan kunci API, model, GPU, akun, atau layanan GitHub. Paket ini untuk satu operator dan satu proses API. Port web hanya terikat ke loopback. Jangan menerbitkannya ke internet.

## Jalankan dari image yang sudah tersedia

Dari folder berisi `docker-compose.offline.yml` jalankan perintah berikut dengan Docker Desktop dalam mode Linux containers.

```powershell
docker compose -p osc-local -f docker-compose.offline.yml up -d --no-build --pull never --wait
docker compose -p osc-local -f docker-compose.offline.yml ps
Invoke-RestMethod http://127.0.0.1:5173/api/editor/ready
```

Jika port dipakai, tetapkan `$env:OSC_WEB_PORT = "5180"` sebelum menjalankan Compose dan buka port tersebut. Hentikan layanan dengan `docker compose -p osc-local -f docker-compose.offline.yml down`. Gunakan nama proyek yang sama setiap kali membuka pustaka. Opsi `down -v` menghapus data.

## Alur kerja

1. Pilih **Buka video lokal**, masukkan video hingga 2 GB dan, bila ada, SRT UTF-8. Waktu SRT mengikuti video sumber. Isi awal dan akhir dalam detik bila hanya perlu satu rentang. Gunakan video yang belum memiliki teks permanen.
2. Klik **Siapkan klip**. Saat proses selesai, buka **Edit subtitle** dari kartu hasil. Tanpa SRT, jeda pada ruang waktu kosong lalu ketik satu atau beberapa kata di **Tambah teks**. Waktu dari SRT dan pembagian kalimat ditandai sebagai perkiraan.
3. Cari dan klik kata untuk menuju waktunya. Ubah isi atau batas waktunya. **Pecah** memakai posisi kursor atau titik tengah. **Gabung** menyatukan kata dengan kata berikut dalam kelompok yang sama. Menghapus kata tidak memotong gambar atau suara.
4. Ubah preset, ukuran, warna, garis tepi, sorotan, jumlah kata, atau posisi melalui **Tampilan**. Spasi memutar atau menjeda di luar kolom input. Gunakan tombol undo/redo atau Ctrl/Cmd+Z dan Ctrl/Cmd+Shift+Z. Jika worker browser tidak tersedia, jeda untuk melihat frame dari FFmpeg lokal.
5. Tunggu **Tersimpan** atau pilih **Ekspor MP4** untuk menyimpan dan langsung merender. Riwayat menyediakan pemutaran, unduhan, pembatalan, ekspor ulang dari revisi yang gagal, dan pemulihan ke draf. Ekspor membaca master bersih setiap kali. Draf yang lebih baru dan hasil lama tetap terpisah.
6. Bila tab lain lebih dulu menyimpan, salin koreksi yang belum tersimpan sebelum memuat ulang. Draf tab lain dilindungi dari penimpaan.

Klip dari generasi dashboard Docker lengkap juga dapat diedit bila dibuat dengan `OSC_WEB_EDITOR=1` (default di `docker-compose.yml`). Mode lengkap tetap memerlukan dependensi dan provider sesuai pengaturan generasinya. Paket offline hanya menyediakan impor lokal dan revisi. Kedua proyek Compose memiliki volume terpisah. Arsip image tidak berisi proyek video pengguna.

Klip lama yang tercatat dibuat dengan `no_subs` dapat diimpor ulang dari kartu **Siapkan bahan edit** sebagai job lokal baru. Jika hanya ada MP4 bertulisan permanen, unduh hasilnya atau impor ulang sumber bersih. Editor tidak dapat menghapus teks yang sudah menjadi piksel. Mode diagnostik renderer tetap memakai alur asli.

## Tahap 2 · Potongan dan transkrip

Di kartu hasil, pilih **Edit subtitle → Potongan**. Monitor **Sumber** mengikuti berkas asli. Monitor **Hasil** mengikuti urutan klip yang akan diekspor, termasuk intro bila tersedia. Di layar kecil gunakan tombol untuk berpindah monitor. Ketika salah satu video diputar, video lainnya dijeda.

1. Cari kata pada transkrip sumber dan klik untuk menuju ucapan tersebut. **Ikuti** menggeser daftar mengikuti pemutaran. Gunakan **+** dan **−** untuk mengubah skala waveform. Tanpa transkrip, gunakan waktu dan gambar. Tanpa audio, penggaris dan batas potong tetap tersedia.
2. Pilih satu bagian pada **Susunan klip**. Tetapkan **In** dan **Out**, lalu **Terapkan batas**. Batas akhir adalah frame pertama yang tidak disertakan. Menyeret handle waveform langsung menerapkan perubahan saat dilepas. Matikan **Snap kata** untuk presisi per frame.
3. **Pisah** membagi bagian pada posisi saat ini. **Buang rentang** menghapus gambar, audio, dan subtitle pada rentang terpilih. **Tambah** menyisipkan rentang dari sumber. **Duplikat** menyalin bagian beserta koreksi teks. Gunakan panah atas dan bawah untuk mengubah urutan. Ikon tempat sampah membuang seluruh bagian aktif.
4. **Silence Trim** menunjukkan kandidat dari amplitudo audio di jendela aktif. Ambang sekitar −38 dBFS selama minimal 400 ms menyisakan dua frame di masing-masing sisi. Dengarkan sebelum menghapus karena ucapan lirih juga bisa terdeteksi. Klik **Pulihkan** di antara dua bagian untuk menyisipkan kembali celah sumber yang tertera. Jeda tanpa teks saja tidak memicu penghapusan.
5. Tunggu label **Belum diperbarui** hilang, lalu klik **Dengar sambungan** untuk memutar sekitar 1,2 detik di kedua sisi. Klik waktu bertanda panah di atas Hasil untuk menuju frame sumber bagian utama. Kembali ke **Subtitle** untuk mengoreksi teks setiap kemunculan secara terpisah, lalu ekspor.

| Pintasan di luar kolom input | Fungsi |
| --- | --- |
| Spasi | Putar atau jeda monitor aktif |
| I / O | Tetapkan awal / akhir |
| S | Pisah pada playhead |
| ← / → | Mundur / maju satu frame pada skala 30 fps |
| Ctrl/Cmd+Z / Ctrl/Cmd+Shift+Z | Urungkan / ulangi |

**Bahan yang diperlukan.** Susunan tersimpan di draf dan setiap revisi ekspor. Preview memakai proxy lokal bila perlu. Ekspor membaca master bersih atau sumber resolusi asli. Dalam satu klip, batasnya 128 bagian dan 6.000 kata pada hasil. Transkrip sumber ditampilkan per jendela. Untuk video panjang, mulai dengan satu rentang pendek agar jumlah kata hasil tetap dalam batas.

Untuk proyek tahap 1, editor memulihkan konteks dari materi yang masih tersimpan. SRT lama hanya memiliki kata dalam rentang impor awal. Impor baru menyimpan SRT sepanjang sumber. Saat sumber hilang, gunakan **Hubungkan video asli** dengan berkas yang fingerprint-nya sama. Potongan yang seluruhnya berada di master tetap bisa dipangkas.

Intro yang sudah dirender dipertahankan. Pada klip generasi yang memiliki campuran musik atau B-roll permanen, penyusunan ulang yang membutuhkan aset terpisah diblokir. Penambahan materi di luar master juga diblokir bila memerlukan rekonstruksi layout split, musik, atau overlay. Materi sumber standar disesuaikan ke dimensi hasil dengan crop tengah. Penggantian framing dan remix audio termasuk tahap berikutnya. Paket ini tidak menjalankan transkripsi AI otomatis.

## Persiapan image di mesin dengan internet

Dari root repositori, jalankan sekali atau setelah mengubah kode. Build memerlukan akses ke image dasar, apt, PyPI dan npm. Menjalankan paket yang sudah disiapkan tidak memerlukan proses build.

```powershell
docker compose -p osc-local -f docker-compose.offline.yml config --quiet
docker compose -p osc-local -f docker-compose.offline.yml build
docker image save -o osc-editor-v2.tar osc-backend:editor-v2 osc-dashboard:editor-v2
Get-FileHash -Algorithm SHA256 osc-editor-v2.tar
```

Untuk mesin Linux Docker dengan arsitektur yang sama, salin tar, checksum, Compose, dokumen ini dan lisensi. Verifikasi SHA-256 di tujuan lalu jalankan `docker image load -i osc-editor-v2.tar` dan perintah startup di atas. Simpan tar di luar konteks build. Aset font dan lisensinya berada di `web/fonts` dan di image backend.

## Data dan pemeriksaan

- `osc-local_uploads` menyimpan unggahan, `osc-local_outputs` menyimpan hasil beserta `jobs.json`, `osc-local_editor` menyimpan SQLite, master, draf, dan revisi. `osc-local_fonts` disediakan untuk font kustom. Hentikan kedua layanan sebelum mencadangkan keempat volume. Pulihkan semua volume dari backup yang sama ke proyek kosong.
- Sisakan ruang untuk sumber, master, video hasil dan setiap ekspor. Saat API hidup kembali, tugas yang terputus ditandai agar dapat diekspor ulang.
- Jalankan `docker compose -p osc-local -f docker-compose.offline.yml logs --tail 80` jika startup gagal. Periksa `ready`, `offline` dan daftar font di endpoint readiness.
- Untuk menguji tanpa mengisi pustaka utama, gunakan proyek terpisah. Tes browser menggunakan Chromium Playwright dan membuat video sintetis dengan image backend lokal.

```powershell
$env:OSC_WEB_PORT = "5178"
docker compose -p osc-editor-test -f docker-compose.offline.yml up -d --no-build --pull never --wait
npm.cmd --prefix ./web/dashboard run test:editor
npm.cmd --prefix ./web/dashboard run test:editor:e2e
python -m pytest -q tests/test_web_editor.py tests/test_web_cuts.py
docker compose -p osc-editor-test -f docker-compose.offline.yml down
Remove-Item Env:OSC_WEB_PORT
```

Siapkan npm ci di `web/dashboard`, Chromium Playwright, pytest dan dependensi Python sebelum mengisolasi lingkungan pengujian. Tes media memerlukan FFmpeg dengan libass dan ffprobe. Tes integrasi renderer lengkap memerlukan pula dependensi visi dari proyek. Jalankan tes tersebut dalam lingkungan lengkap agar tidak dilewati. Lihat [rencana tahap 1](plans/web-clip-editor-offline.md#tahap-1--subtitle-dan-revisi) untuk cakupan.

## Hasil verifikasi paket editor-v2

Pengujian memakai Docker Desktop Linux/amd64, FFmpeg 5.1.9 dengan libass, Chromium Playwright dan video sintetis. Image produksi bernama `osc-backend:editor-v2` dan `osc-dashboard:editor-v2`.

| Pemeriksaan | Hasil |
| --- | --- |
| Pytest dalam container pengujian lengkap dengan `--network none` | 293 lulus, tanpa skip. Satu peringatan deprekasi dari dependensi FastAPI. |
| Unit test JavaScript | 4 lulus untuk perubahan kata, batas waktu intro, pemetaan sumber, penghapusan rentang dan snap. |
| Playwright melalui Nginx dan FastAPI | 5 skenario lulus pada ukuran desktop dan ponsel. Skenario desktop memblokir dan mencatat permintaan eksternal. Tidak ada percobaan akses eksternal yang terdeteksi. |
| Potongan dan pratinjau | Susunan B–A–B, perluasan dari luar klip, pengeditan kata berulang, handle waveform, deteksi hening, pemulihan gap, MKV, VFR dan rotasi 90°. |
| Media panjang | Transkrip 20.000 kata diuji terpisah. Waveform untuk sumber sintetis satu jam berhasil diproses di container dengan batas 256 MiB. Respons berisi 1.407 pasang puncak untuk ikhtisar dan 600 pasang untuk jendela enam detik. |
| Pembuatan ulang kedua container | Draf, daftar versi, dan respons HTTP 206 untuk potongan media tetap tersedia. |
| Validasi SRT rusak | Job mengembalikan pesan kesalahan dan tidak menerbitkan klip. |

Tes integrasi renderer memakai transkrip yang sudah disiapkan, Hook V1 dan V2, smart trim, Gaming Split, serta audio AAC. Tes juga membandingkan fingerprint video asli dan klip tetangga setelah dua ekspor. Integrasi provider AI daring, pengunduhan sumber, pengenalan suara dari model nyata, dan kesamaan visual setiap animasi tipografi lama belum diuji secara menyeluruh. Pengujian layar ponsel memakai emulasi ukuran viewport di Chromium.

Untuk mengulang pilihan tes Python pada lingkungan lengkap, jalankan dari root repositori.

```sh
python -m pytest -q tests/test_web_editor.py tests/test_web_cuts.py tests/test_worker.py tests/test_api_startup.py tests/test_runner_compatibility.py tests/test_channel_equivalence.py tests/test_usage_analytics.py tests/test_vllm_web.py tests/test_trim_core.py tests/test_subtitle_core.py tests/test_typography_core.py tests/test_gaming_split.py tests/test_hook_core.py tests/test_broll_core.py tests/test_voiceover_core.py tests/test_jobs.py tests/test_api_logging.py tests/test_render_layout_core.py
```

Uji waveform panjang dapat dijalankan dari PowerShell tanpa menyentuh volume pustaka.

```powershell
Get-Content -Raw tests/editor/fixtures/long_source.py | docker run -i --rm --network none --pull never --memory=256m --memory-swap=256m --cpus=2 osc-backend:editor-v2 python -B -
```
