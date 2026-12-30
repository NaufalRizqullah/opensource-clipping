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

Secara bawaan editor mempertahankan intro yang sudah dirender. Buka **Komposisi** untuk menggantinya. Pada klip generasi yang memiliki campuran musik atau B-roll permanen, penyusunan ulang yang membutuhkan aset terpisah diblokir. Penambahan materi di luar master juga diblokir bila memerlukan rekonstruksi layout split, musik, atau overlay. Paket ini tidak menjalankan transkripsi AI otomatis.

## Tahap 3 · Bingkai dan Gaming Split

1. Buka **Edit subtitle → Bingkai**. Monitor **Sumber** menampilkan piksel video setelah rotasi. **Hasil** mengikuti posisi pemutaran klip. Pada ponsel, ketuk nama monitor untuk berpindah. Gunakan penggeser di bawah sumber untuk memeriksa bagian tertentu.
2. Pilih **9:16**, **16:9**, **1:1**, **3:4** atau **4:5**. Resolusi menyatakan sisi pendek. **Tinggi sumber** memakai tinggi video yang sudah diputar sebagai sisi pendek. Misalnya sumber 1920 × 1080 menghasilkan 1080 × 1920 pada 9:16. Ukuran hasil dibulatkan ke piksel genap. Rasio dan resolusi berlaku untuk seluruh klip. Perubahan rasio memusatkan ulang kotak manual dan mengakhiri Gaming Split.
3. Untuk klip dengan beberapa potongan, pilih **Bagian aktif**, lalu **Bagian ini** atau **Semua bagian** sebelum mengubah komposisi. **Salin ke semua bagian** mengganti pengaturan bagian lain. Duplikasi dan pemisahan mewarisi bingkai induk. **Asli** memulihkan komposisi awal tanpa menghapus potongan atau koreksi teks.
4. Di **Komposisi**, pilih **Crop tengah** atau **Crop manual**. Geser kotak ungu atau tarik sudutnya. Kotak yang sedang fokus dapat digeser dengan panah, Shift untuk sepuluh piksel, Alt untuk mengubah ukuran. Koordinat numerik mengikuti urutan x, y, lebar dan tinggi, dipisahkan tanda titik dua. Ukuran crop manual minimal 16 piksel per sisi.
5. Untuk **Gaming Split**, pilih rasio **9:16**. Klik **Kamera manual**, lalu tentukan kotak webcam atau masukkan koordinat, misalnya `24:480:400:240` untuk sumber yang cukup besar. Garis putus-putus hijau menunjukkan area gameplay. Pilih crop gameplay **1:1** atau **3:4** dan tinggi kamera **1–99%** atau **Otomatis**. Bila tinggi alami tidak menyisakan ruang untuk gameplay, persentase manual berlaku. Subtitle mengikuti batas panel aktual. **Reset posisi subtitle** mengembalikan posisi kustom ke sana.
6. Setelah dilepas, kotak menentukan frame lokal saat video pratinjau masih dirender. Tunggu video siap sebelum memutarnya. Periksa hasil dan pilih **Ekspor MP4**. Setiap ekspor baru memiliki thumbnail tersendiri di **Riwayat**. Teks, posisi panel dan thumbnail mengikuti dimensi hasil. Rangkaian gambar memakai sumber asli dan campuran audio tetap mengikuti potongan.

**Batas bahan.** Jika sumber hilang, hubungkan kembali berkas yang sama melalui **Potongan**. **Bingkai asli** mempertahankan split screen dan camera switch yang sudah dirender. Crop baru memakai gambar sumber tanpa efek kamera lama. Tidak ada diarization baru. Hook dari sumber yang sama mengikuti bagian pertama yang mencakup awal hook, atau bagian pertama klip jika potongan itu sudah hilang. Hook kustom, flash, glitch dan narasi yang sudah menyatu tetap memakai gambar master. Klip dengan B-roll permanen tetap dapat diperbaiki subtitlenya. Untuk membingkai ulang, buka **Komposisi → B-roll → Pisahkan B-roll** dengan sumber bersih yang tersedia.

### Deteksi wajah opsional

Paket dasar berjalan tanpa model. **Otomatis** di Gaming Split memakai hasil yang sudah tersimpan jika tersedia. Tanpa hasil yang meyakinkan, video tetap berupa crop tengah 9:16 dengan posisi subtitle normal. Pemilihan kamera manual tersedia sepanjang sumber ada.

Untuk menambahkan deteksi lokal CPU, muat arsip tambahan dan gunakan kedua file Compose. Ganti kembali ke perintah Compose dasar untuk menonaktifkan detektor. Volume pustaka sama.

```powershell
docker image load -i osc-editor-v4-vision.tar
docker compose -p osc-local -f docker-compose.offline.yml -f docker-compose.vision.yml up -d --no-build --pull never --wait
```

Setelah `capabilities.detector` bernilai `true`, pilih **Wajah otomatis** atau **Gaming Split → Otomatis** dan klik **Deteksi lokal**. OpenCV memeriksa hingga sembilan frame bagian aktif. Hasilnya satu kotak tetap untuk komposisi tersebut. Wajah kecil, bergerak atau lebih dari satu dapat menyulitkan deteksi. Periksa hasil sebelum menyalinnya ke semua bagian. Draf menyimpan kotak hasil dan pilihan otomatis secara terpisah. Perubahan teks dan ekspor ulang tidak menjalankan deteksi. Image memuat OpenCV headless 4.11.0.86 dan NumPy 1.26.4, termasuk model `haarcascade_frontalface_default.xml` sebesar 930127 byte dengan SHA-256 `0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0`.

## Tahap 4 · Komposisi

Buka **Edit subtitle → Komposisi** pada kartu hasil. Atur beberapa tab sekaligus, lalu klik **Terapkan komposisi** untuk membuat satu perubahan draf. **Batalkan** membuang pengaturan yang belum diterapkan. Tunggu **Tersimpan** dan pratinjau selesai. Klik Hook, Narasi, atau Isi utama untuk menuju bagian itu. Pilih **Dengar 6 detik** di posisi yang ingin diperiksa sebelum **Ekspor MP4**. Video dan audio pratinjau dirender di CPU lokal, sehingga klip panjang dapat memerlukan waktu. Riwayat menyimpan resep tiap ekspor beserta ID asetnya.

### Pembuka

- Masukkan **Judul di video** untuk menampilkan teks 0,1–30 detik dari awal. Tentukan preset, ukuran, warna dan posisi. Kosongkan untuk menghapus. Judul video berada di layer tersendiri dan tetap tampil bila subtitle dimatikan. Judul metadata tetap sama.
- Pilih **Asli** untuk menjaga hasil aktual, **Tanpa hook**, **Hook V1** untuk satu rentang sumber sepanjang 1–10 detik, atau **Hook V2** untuk 2–6 cuplikan. Gunakan detik sumber dan panah untuk mengurutkan. Pilih **Langsung**, **Flash putih** atau **Glitch**. Durasi transisi 1–30 frame berlaku sesudah setiap cuplikan, termasuk yang terakhir.
- Koreksi kata tetap independen saat cuplikan ditukar. Centang **Salin koreksi isi ke semua kemunculan** bila teks dari kemunculan pertama di isi utama perlu disalin ke kemunculan lain dengan waktu sumber yang sama. Aksi ini berlaku sekali saat diterapkan.

### B-roll

Unggah video lokal dan pilih **Tambah B-roll**. Geser bilah untuk memindahkan, tarik tepinya untuk memangkas atau isi angka dalam detik. **Mulai footage** menentukan posisi baca dalam video sisipan. Gunakan panah untuk mengubah urutan tumpukan hingga 16 lapisan. Lapisan terakhir tampil paling depan. Audio sisipan disenyapkan secara default. Jika aset hilang atau berubah, ganti video atau hapus lapisannya.

| Ikuti waktu | Perilaku saat susunan berubah |
| --- | --- |
| Isi utama | Waktu dihitung sesudah hook dan narasi. |
| Ucapan | Posisi mengikuti bagian sumber yang dipakai. Seek, zoom dan fade berlanjut melewati jeda yang dibuang. |
| Hasil | Posisi tetap dihitung dari awal video hasil. |

Pada Gaming Split, sisipan mengisi area gameplay. Flash dan glitch tetap terlihat. Subtitle dan judul ditambahkan sesudah gambar disusun. Untuk hasil generasi yang sudah memuat B-roll, pilih **Pisahkan B-roll** agar gambar dibuat ulang dari sumber bersih. Jika kamera atau efek lama menyatu dengan gambar, periksa kembali tab **Bingkai**. Kembali ke B-roll asli untuk menjaga tampilan master. Bila versi lama hanya menyimpan nama atau sidik jari aset, unggah pengganti secara lokal.

### Audio dan koleksi musik

- Atur volume 0–200%, senyap, fade awal dan akhir pada suara sumber, narasi dan musik yang tersedia. **Unggah audio** menerima antara lain WAV, MP3, M4A, Ogg dan FLAC. Pilih berkas yang diunggah di **Lagu aktif** atau **Suara narasi**. Batas per unggahan 2 GiB.
- **Mulai lagu** menentukan titik masuk dalam berkas musik. Lagu diulang mengikuti panjang program. **Background** menjaga level musik. **Ducking** meredupkannya ketika ada suara. Campuran stereo memakai 48 kHz, 1.600 sampel per kanal per frame pada 30 fps dan limiter sebelum enkode AAC.
- Rekaman narasi pengganti diputar di atas gambar diam sebelum isi utama, dengan tambahan setengah detik di akhir. Isi teks narasi bila diperlukan. Pembagian waktu kata adalah perkiraan dan dapat dikoreksi di Subtitle. Transkrip sumber tetap utuh.
- Untuk klip yang dibuat oleh generator web, pertahankan campuran asli atau pilih suara tanpa musik atau lagu pengganti untuk memakai sumber sebelum mixing. Jika hanya hasil akhir tersedia lewat **Siapkan bahan edit**, kontrol campuran berlaku untuk seluruh suara dan trek terpisah dikunci. Saat mengimpor sendiri, gunakan video bersih karena editor tidak dapat memisahkan musik atau tulisan yang sudah menyatu.
- Koleksi MP3 bersifat opsional. Compose memasang `./assets/bgm` dari folder Compose secara baca-saja. Isi subfolder `chill`, `upbeat`, `sad`, `epic` atau `suspense` dengan lagu yang boleh digunakan. Untuk folder lain, tetapkan misalnya `$env:OSC_BGM_DIR = 'D:\Media\bgm'` sebelum menjalankan Compose. Arsip image tidak menyertakan koleksi lagu. Pilih satu lagu atau gunakan **Acak lagu**. Bila suasana kosong, editor mencoba `chill`. Salinan lagu terpilih disimpan dalam volume editor sehingga membuka ulang dan mengekspor tidak mengacak atau membaca ulang koleksi.

## Persiapan image di mesin dengan internet

Dari root repositori, jalankan sekali atau setelah mengubah kode. Build memerlukan akses ke image dasar, apt, PyPI dan npm. Menjalankan paket yang sudah disiapkan tidak memerlukan proses build.

```powershell
docker compose -p osc-local -f docker-compose.offline.yml config --quiet
docker compose -p osc-local -f docker-compose.offline.yml build
docker image save -o osc-editor-v4.tar osc-backend:editor-v4 osc-dashboard:editor-v4
Get-FileHash -Algorithm SHA256 osc-editor-v4.tar
# Opsional untuk deteksi wajah lokal
docker compose -p osc-local -f docker-compose.offline.yml -f docker-compose.vision.yml build backend
docker image save -o osc-editor-v4-vision.tar osc-backend:editor-v4-vision
```

Untuk mesin Linux Docker dengan arsitektur yang sama, salin tar, checksum, Compose, dokumen ini dan lisensi. Verifikasi SHA-256 di tujuan lalu jalankan `docker image load -i osc-editor-v4.tar` dan perintah startup di atas. Simpan tar di luar konteks build. Aset font dan lisensinya berada di `web/fonts` dan di image backend.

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
python -m pytest -q tests/test_web_editor.py tests/test_web_cuts.py tests/test_web_framing.py tests/test_web_composition.py
docker compose -p osc-editor-test -f docker-compose.offline.yml down
Remove-Item Env:OSC_WEB_PORT
```

Siapkan npm ci di `web/dashboard`, Chromium Playwright, pytest dan dependensi Python sebelum mengisolasi lingkungan pengujian. Tes media memerlukan FFmpeg dengan libass dan ffprobe. Tes integrasi renderer lengkap memerlukan pula dependensi visi dari proyek. Jalankan tes tersebut dalam lingkungan lengkap agar tidak dilewati. Lihat [rencana tahap 1](plans/web-clip-editor-offline.md#tahap-1--subtitle-dan-revisi) untuk cakupan.

## Hasil verifikasi paket editor-v4

Pengujian memakai Docker Desktop Linux/amd64, FFmpeg lokal, Chromium Playwright dan media sintetis. Pengujian ponsel memakai viewport 390 × 844 di Chromium.

| Pemeriksaan | Hasil |
| --- | --- |
| Pytest dengan `--network none` | 349 tes lulus dari 20 berkas, termasuk 18 tes komposisi. Satu peringatan deprekasi dari dependensi FastAPI. |
| Unit test JavaScript | 8 lulus, termasuk geser, pangkas, urutan lapisan dan panjang intro. |
| Playwright melalui Nginx dan FastAPI | 9 skenario lulus. Hook V1 dan V2, validasi, judul, B-roll, rekaman, pilihan lagu, pratinjau audio, perubahan transisi, ekspor dan pemulihan draf. Skenario komposisi desktop tidak mencatat permintaan eksternal. |
| Media | Pemeriksaan warna pada sambungan dan Gaming Split, batas audio transisi, pelemahan nada musik saat ducking, narasi lebih panjang dari isi, sumber tanpa suara, aset hilang dan ekspor ulang setelah kegagalan. |
| Pemulihan offline | Setelah ekspor lain mengganti cache render, draf dipulihkan dan kedua container dibuat ulang dengan katalog kosong. Draf, ID aktif dan sidik jari lagu tetap sama. Render ulang menghasilkan SHA-256 MP4 identik dengan ekspor pertama pada sampel 357 frame, video dan audio 11,9 detik, AAC 48 kHz. Video merespons HTTP 206 dan thumbnail HTTP 200. |
| Paket | SHA-256 kedua arsip dan kedua file Compose terverifikasi. `docker image load` berhasil. Profil CPU dasar dan profil deteksi opsional berjalan lokal. Startup dari arsip memakai `--no-build --pull never`. |

## Catatan pengujian sebelumnya · editor-v3

Pengujian menggunakan Linux/amd64 dan Chromium Playwright pada Windows. Ukuran ponsel disimulasikan dengan viewport 390 × 844.

| Pemeriksaan | Hasil |
| --- | --- |
| Pytest tanpa jaringan | 331 lulus, termasuk regresi subtitle, potongan, hook V1/V2, kamera tersimpan, input rusak dan sumber hilang. Satu peringatan deprekasi pada dependensi FastAPI. |
| Unit test JavaScript | 6 lulus, termasuk konversi piksel sesudah rotasi, letterbox, perubahan ukuran layar dan drag empat sudut. |
| Playwright pada Nginx dan FastAPI | 7 skenario lulus, termasuk autosave, duplikasi, pemulihan, Gaming Split, validasi dan unduhan MP4. |
| FFmpeg | Perbandingan batas warna pada frame lokal, proxy dan ekspor memiliki toleransi dua piksel. Audio AAC dibandingkan sebelum dan sesudah perubahan rasio pada sampel trim. |
| Detektor opsional | Deteksi wajah dan kamera samping, pratinjau dan ekspor diuji tanpa jaringan pada sampel statis. Ini belum mengukur akurasi pada siaran langsung. |
| Persistensi | Kedua container dibuat ulang dengan profil deteksi. Isi draf dan ID versi aktif sama, video merespons HTTP 206 dan thumbnail HTTP 200. |
| Arsip | SHA-256 kedua arsip dan kedua file Compose terverifikasi. Image dimuat dengan `docker image load`, lalu dashboard dibuka dengan `--no-build --pull never`. |

## Catatan pengujian sebelumnya · editor-v2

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
python -m pytest -q tests/test_web_editor.py tests/test_web_cuts.py tests/test_web_framing.py tests/test_web_composition.py tests/test_worker.py tests/test_api_startup.py tests/test_runner_compatibility.py tests/test_channel_equivalence.py tests/test_usage_analytics.py tests/test_vllm_web.py tests/test_trim_core.py tests/test_subtitle_core.py tests/test_typography_core.py tests/test_gaming_split.py tests/test_hook_core.py tests/test_broll_core.py tests/test_voiceover_core.py tests/test_jobs.py tests/test_api_logging.py tests/test_render_layout_core.py
```

Uji waveform panjang dapat dijalankan dari PowerShell tanpa menyentuh volume pustaka.

```powershell
Get-Content -Raw tests/editor/fixtures/long_source.py | docker run -i --rm --network none --pull never --memory=256m --memory-swap=256m --cpus=2 osc-backend:editor-v4 python -B -
```
