# Roadmap OpenSource Clipping di Starwish

**Target versi pertama:** satu URL YouTube publik atau satu MP4 bersuara menghasilkan 1–3 highlight dari **seluruh video**. Setiap klip siap diputar dan punya audio, subtitle, thumbnail, serta judul dan caption. Pengguna bisa mengoreksi waktu dan merender ulang pilihannya. Target 1–3 klip dan 720p adalah usulan untuk pengujian awal. Batas akhir mengikuti pengukuran pada workspace Starwish.

## Titik awal

Job awal `job_01M83X4VMFD7PTPRM2VYYBPA9S` menghasilkan MP4 720 × 1280 berdurasi 59,4 detik dengan suara dari video YouTube contoh. Rentang 0,2–59,6 detik merupakan default versi awal. Sejak 0.38.0, gunakan `ranges` untuk mengulang potongan itu. Versi `0.2.0` menerima 1–3 rentang pilihan pengguna. Pada satu job pengembangan Starwish (`job_01M84D9Y75GY6RY3G8SBXCA9XE`), permintaan 06:00–06:45 menghasilkan MP4 45 detik dengan audio AAC. Uji live ini mencakup satu rentang YouTube. [Agen saat ini](opensource-clipping/agent.yaml) · [Pengambilan sumber](opensource-clipping/workspace_job.py)

Pada job `job_01M84DS03CQJK40FF6NKM8HTYW`, ketiga rentang 06:00–06:45, 17:03–17:48 dan 34:00–34:45 menghasilkan klip bersuara. Job tahap 2 `job_01M8FNQ5EDW2JSW8WW7KBC2EQ4` mengulang rentang tersebut pada versi `0.3.0`. Agen memakai caption otomatis bahasa Inggris dari YouTube. Sebanyak 25, 24 dan 18 cue pada ketiga SRT cocok dengan waktu transkrip sumber setelah dikurangi waktu mulai klip. Pada job `job_01M8H27AY37HG2T7E0H8QPW2XV`, Whisper small di CPU menghasilkan enam entri SRT untuk lampiran MP4 45 detik. Job `job_01M8H3R56GJWC1C7PX075PW3JW` kemudian menjalankan Whisper medium pada T4 menggunakan CUDA FP16 untuk MP4 yang sama. Hasilnya enam entri SRT dengan jeda tanpa teks dari detik 10,50 hingga 29,83. Untuk menutup tahap 2, periksa caption YouTube yang sudah dibersihkan pada satu render sebelum menguji pemilihan highlight otomatis pada tahap 3.

## Urutan pengerjaan

| Tahap | Fitur yang ditambahkan | Kapan dianggap selesai |
| --- | --- | --- |
| 1. Render pilihan pengguna | Terima waktu mulai/akhir untuk 1–3 potongan. Gunakan waktu absolut terhadap sumber. Untuk YouTube, ambil rentang yang diminta dengan margin untuk keyframe, lalu potong tepat pada waktunya. Untuk MP4, baca langsung berkas di workspace. Sertakan manifest hasil per klip. | Pada video contoh, render satu interval setelah menit ke-5 dan satu dekat akhir. Cocokkan adegan dan suara dengan sumber. Uji MP4 yang sama, permintaan di luar durasi, dan contoh 0,2–59,6 detik yang sudah lulus. |
| 2. Transkrip dan subtitle | Ambil subtitle YouTube sepanjang video dalam bahasa yang dipilih jika tersedia. Untuk MP4 atau video tanpa subtitle, uji Faster-Whisper `medium` pada T4 dengan `float16`. Simpan teks dan waktu absolut. Pakai modul subtitle proyek untuk membuat subtitle biasa dan karaoke saat waktu per kata tersedia. | Coba satu video ber-caption dan satu MP4 percakapan tanpa caption. Putar klip dari awal, tengah, dan akhir untuk memeriksa sinkronisasi. Ukur waktu transkripsi video panjang sebelum menetapkan durasi maksimum. Tahap 1–2 dapat digunakan tanpa API key model. |
| 3. Pemilihan highlight dan metadata | Versi agen 0.5.0 menyiapkan satu highlight untuk URL tanpa rentang. Qwen3-4B-AWQ melalui vLLM pada T4 job membaca seluruh transkrip dan memberi skor pada kandidat tiap bagian. Hasil memuat rentang, judul dan alasan. Versi 0.6.0 menambahkan `clips` (1–3) dan mengurutkan hasil menurut skor dengan rentang sumber yang terpisah. | Proses transkrip sekitar 50 ribu token dengan batas konteks 16 ribu. Periksa semua bagian tercakup dan waktu kandidat tidak tumpang-tindih. Sediakan contoh dengan momen penting dekat akhir. Bandingkan hasil dengan Studio, lalu nilai kualitas pilihan dengan menonton klip. Uji satu dan tiga klip. |
| 4. Hasil siap unggah | Gunakan modul render proyek untuk pelacakan wajah, gaya subtitle, thumbnail berjudul, dan watermark. Tambahkan pilihan rasio, judul/deskripsi/tag YouTube dan caption TikTok. Izinkan pengguna membawa kembali pilihan dan mengubah waktu atau gaya tanpa mengulang analisis model. | Satu job otomatis menghasilkan tiga klip beserta thumbnail dan metadata yang cocok. Periksa wajah tetap masuk frame, subtitle terbaca, audio sinkron, dan semua berkas dapat diunduh. Uji render ulang dari hasil analisis di job baru. |
| 5. Fitur kreatif dan podcast | Integrasikan musik latar dan ducking, hook/multi-hook, tipografi kinetik, pemangkasan segmen, B-roll dari lampiran, split-screen, perpindahan kamera dan voice-over. Sebagian fitur ini sudah masuk tahap 4. Pencarian Pexels otomatis dilewati. | Uji tiap fitur sendiri. Lanjutkan dengan klip pendek yang memakai hook, subtitle dan BGM serta podcast dua orang dengan perpindahan pembicara. Ukur waktu dan disk CPU sebelum menawarkan masing-masing mode. |
| 6. Pengalaman Web Studio dan distribusi | Hubungkan formulir Studio ke alur kirim job, lihat progres, putar pratinjau, pilih/edit kandidat, dan unduh. Tentukan mekanisme autentikasi yang didukung sebelum menyambungkan frontend publik. Rancang unggah terjadwal YouTube/Facebook dan tracker sebagai tindakan terpisah yang memerlukan akun tujuan dan penyimpanan status lintas job. | Pengguna bisa menyelesaikan alur dari browser tanpa kredensial pemilik terpapar. Uji penjadwalan dengan akun uji dan persetujuan tersendiri. Mengulang job tidak boleh membuat posting duplikat. |

**Target minimum yang saya usulkan adalah tahap 1–4.** Tahap 5–6 membawa fitur lanjutan dan pengalaman web mendekati proyek GitHub. Antarmuka Studio yang ada tetap dapat digunakan selama integrasi berlangsung. [Daftar fitur proyek](https://github.com/NaufalRizqullah/opensource-clipping#-features) · [Web Studio proyek](https://github.com/NaufalRizqullah/opensource-clipping#-web-studio-github-pages--remote-gpu)

### Rincian tahap 4S sampai 4Y

Nomor tahap mengikuti usulan awal. Versi paket agen dicatat terpisah. Status di bawah berlaku untuk agen Starwish. Lihat juga [mode podcast di Studio](../../../wiki/5-Podcast-Modes.md).

| Tahap | Fitur | Status agen |
| --- | --- | --- |
| 4S | Watermark PNG transparan | Tersedia sejak 0.28.0. Pengaturan jarak tepi dan ukuran teks menyusul di 0.29.0. |
| 4T | Koleksi BGM dan volume | Tersedia sejak 0.30.0. Pemilihan musik sesuai suasana (0.31.0) dan normalisasi loudness (0.32.0) melengkapi tahap ini. |
| 4U | Kamera mengikuti pembicara aktif | Uji lokal mode `switch` dengan data manual (0.33.0) dan otomatis (0.34.0). |
| 4V | Diarization dan peredupan pembicara pasif | Uji lokal mode `dim` dengan Sortformer dan gerakan bibir per adegan (0.34.0). Validasi workspace masih menunggu. |
| 4W | AI voice-over dan narasi otomatis | [Narasi pembuka](README.md#narasi-pembuka-dengan-ai) dari Qwen atau naskah pengguna dan suara Supertonic 3 (0.35.0). Uji lokal dengan podcast. Ukuran dan waktu build Starwish masih perlu diukur. |
| 4X | Ekspor 1440p, 2160p dan resolusi sumber | Opsi `render_height` ditambahkan di 0.36.0. Default tetap 1080p. Belum diuji. |
| 4Y | Encoding GPU NVENC | Opsi `video_encoder` ditambahkan di 0.37.0. Default CPU. Jika NVENC tidak tersedia, agen memakai libx264. Belum diuji. |

4U dan 4V berbagi data waktu bicara. Kedua mode [speaker_focus](README.md#fokus-pembicara-4u-dan-4v) diuji lokal pada podcast `D5MnF6tq8ao` menit 03:12–03:52. Periksa hasil pada video lain serta ukuran build dan waktu inferensi di workspace sebelum rilis. Fitur podcast tetap mati secara default.

### 5A. Highlight otomatis dari MP4

Sejak 0.38.0, paket lengkap dapat memilih 1–3 highlight dari transkrip penuh MP4 tanpa `ranges`. Jumlah bawaan satu klip. Paket manual tetap memerlukan rentang atau hasil analisis tersimpan. [Panduan input](README.md#memilih-130-highlight-secara-otomatis)

### 5B. Panjang subtitle dan jumlah cuplikan Hook V2

Sejak 0.39.0, `words_per_sub` membatasi jumlah kata bertanda waktu per entri subtitle (1–15, default 5). Saat Hook V2 aktif, `hook_v2_items` membatasi jumlah cuplikan per pembuka (2–6, default 3). [Contoh pengaturan](README.md#cuplikan-pembuka)

### 5C. Sumber subtitle, model dan perangkat Whisper

Sejak 0.40.0, `subtitle_source` mengatur pilihan otomatis, khusus YouTube atau khusus Whisper. Pilih `whisper_model` dan `whisper_device` untuk transkripsi. Default tetap `auto`, `medium` dan `auto`. Uji lokal memakai simulasi model. Unduhan model alternatif dan inferensi di Starwish masih perlu diuji. [Panduan transkripsi](README.md#sumber-subtitle-dan-whisper)

### 5D. Google Drive, TikTok dan Instagram

Sejak 0.41.0, paket lengkap dan manual menerima URL satu video publik. Tool `public-source` mengambil video tanpa cookie YouTube. Workspace memeriksa SHA-256 sebelum memproses MP4. Uji lokal memakai simulasi unduhan dan inferensi. Akses langsung ke tiap platform dari Starwish masih perlu diuji. [Format tautan dan contoh](README.md#google-drive-tiktok-dan-instagram)

### 5E. Pilihan provider AI

Sejak 0.42.0, Qwen lokal tetap menjadi pilihan awal. Pemilik agen bisa mengaktifkan Gemini, NVIDIA NIM, vLLM atau LiteLLM melalui [paket dengan provider tambahan](README.md#pilihan-provider-ai). Uji lokal memeriksa pertukaran teks antara dua proses, validasi keluaran dan isolasi kredensial dengan respons API simulasi. Uji berikutnya di Starwish perlu memastikan proses render bertahan di antara panggilan MCP, kredensial cocok dengan header dan host, serta model dapat menghasilkan JSON sesuai skema.

### 5F. Jumlah highlight dan kapasitas job

Versi 0.43.0 menerima target otomatis 1–30, default 1. Rentang manual tetap 1–3. Klip keempat dan seterusnya dikemas dalam ZIP. Uji lokal mencakup simulasi 30 peringkat, pengurangan hasil karena keterbatasan kapasitas dan render FFmpeg empat klip. Uji dev dengan sumber nyata masih diperlukan untuk mengukur throughput CPU dan T4. [Jumlah dan pengiriman klip](README.md#memilih-130-highlight-secara-otomatis)

### 5G. Pemakaian bersama modul core

Versi 0.44.0 memakai aturan dynamic split langsung dari Studio. Lima modul untuk layout, BGM, bitrate, watermark PNG dan edge glow dimuat melalui satu fungsi. Paket manual, lengkap dan provider mengunci revisi serta SHA-256 yang sama untuk modul bersama. Pengujian lokal mencakup pemuatan modul di luar checkout. [Cara memperbarui core](README.md#modul-core-yang-dipakai-bersama)

### 5H. Subtitle Studio dan Starwish

Versi 0.45.0 memusatkan pembersihan caption YouTube, pengelompokan kata dan waktu sorotan karaoke di [modul core subtitle](../../../clipping/subtitle_core.py). Starwish tetap menggunakan waktu asli untuk karaoke, membatasi kelompok per cue dan menyesuaikan SRT dengan hasil potongan. [Persiapan paket dan pengujian lokal](README.md#modul-core-yang-dipakai-bersama)

### 5I. Pemilihan dan waktu Hook V2

Versi 0.46.0 memusatkan pemeriksaan pilihan cuplikan, transisi dan waktu pemutaran di [hook_core.py](../../../clipping/hook_core.py). Studio tetap mendukung flash putih dan glitch. Starwish mempertahankan pemilihan 3–6 detik per cuplikan, efek suara pada setiap kilatan, dan urutan cuplikan saat render ulang. [Persiapan paket](README.md#modul-core-yang-dipakai-bersama)

### 5J. Pemotongan jeda dan keep_segments

Versi 0.47.0 memakai [trim_core.py](../../../clipping/trim_core.py) untuk mengubah waktu sumber menjadi nomor frame, memeriksa bagian yang dipertahankan, dan menyelaraskan audio dengan hasil potongan. Starwish memakai aturan yang sama saat membuat klip dan membaca hasil analisis lama. Pemotongan jeda tetap opsional dan hanya memengaruhi bagian utama. [Cara kerja dan contoh durasi](README.md#pratinjau-lokal-potongan-jeda)

### 5K. Penempatan dan durasi B-roll

Versi 0.48.0 memakai [broll_core.py](../../../clipping/broll_core.py) untuk menghitung awal dan akhir sisipan. Studio menyesuaikan rentang sumber dengan potongan jeda pada mode hybrid, split-screen, dan camera switch. Starwish menempatkan satu MP4 lampiran pada bagian utama setelah pemangkasan dan menyimpan waktunya di video akhir. Pilihan posisi tengah atau berdasarkan dialog tetap tersedia. B-roll tetap opsional. [Contoh perhitungan](README.md#render-klip-di-starwish)

### 5L. Narasi pembuka

Versi 0.49.0 memakai [voiceover_core.py](../../../clipping/voiceover_core.py) untuk panduan gaya narasi, waktu pembuka, dan sinkronisasi audio. Studio memakai Edge TTS dan Starwish memakai Supertonic 3. Keduanya memutar narasi setelah hook dan sebelum dialog utama. [Pengaturan narasi](README.md#narasi-pembuka-dengan-ai)

### 5M. Thumbnail

Versi 0.50.0 memakai [thumbnail_core.py](../../../clipping/thumbnail_core.py) untuk memilih frame bagian utama setelah pemotongan jeda dan menata judul berdasarkan ukuran font. Studio dan Starwish mempertahankan pilihan font masing-masing. [Judul thumbnail](README.md#judul-thumbnail)

### 5N. Gerakan kamera dan pelacakan wajah

Versi 0.51.0 memakai [framing_core.py](../../../clipping/framing_core.py) untuk zona diam, pergeseran kamera, dan interpolasi posisi crop. Studio memakainya pada mode hybrid, split-screen, dan camera switch. Starwish memakainya pada pelacakan satu wajah dan dynamic split. Pengaturan awal tiap mode tetap sama. [Pelacakan wajah untuk podcast](README.md#pelacakan-wajah-untuk-podcast)

### 5O. Watermark teks dan logo

Versi 0.52.0 memakai [watermark_core.py](../../../clipping/watermark_core.py) untuk sembilan posisi watermark, skala logo, dan transparansi. Studio menyiapkan lapisan watermark sekali per ukuran frame. Starwish tetap mengecilkan logo yang melebihi ruang di dalam margin dan mempertahankan thumbnail tanpa watermark. [Pengaturan watermark](README.md#watermark-teks-atau-logo-png)

### 5P. Rasio video dan tata letak subtitle

Versi 0.53.0 memakai [render_layout_core.py](../../../clipping/render_layout_core.py) untuk ukuran video dan thumbnail pada lima rasio, margin subtitle, ukuran huruf, dan skala kata yang disorot. Studio mempertahankan posisi teks di tengah untuk mode split. Starwish mempertahankan preset CLASSIC dan aturan resolusi sumber. [Dimensi hasil ekspor](README.md#kualitas-ekspor)

### 5Q. Penajaman gambar, cahaya tepi, dan transisi

Versi 0.54.0 memakai [video_effects_core.py](../../../clipping/video_effects_core.py) untuk filter penajaman, perhitungan frame cahaya tepi, dan transisi visual. [Hook V2](../../../clipping/hook_core.py) tetap menentukan waktu kilatan dan efek suara. Hook tunggal di Starwish menggeser warna pada maksimal empat frame terakhir tanpa menambah durasi. [Pengaturan efek](README.md#penajaman-gambar-dan-cahaya-tepi)

Untuk ekspor MP4 di Studio, tahap akhir cahaya tepi mempertahankan waktu gambar dan menyalin audio AAC tanpa mengodekannya ulang. Starwish tetap menggabungkan cahaya tepi saat render utama.

### 5R. Advanced Typography

Versi 0.55.0 memakai [typography_core.py](../../../clipping/typography_core.py) untuk memilih font dan skala kata, menyusun baris, serta membuat animasi `bounce_pop` dan `stagger_up`. Studio tetap menghitung waktu animasi dari awal baris. Starwish memulai animasi saat kata diucapkan dan membatasi durasinya hingga akhir baris. [Pengaturan animasi kata](README.md#animasi-kata-dari-studio)

### 5S. Subtitle YouTube JSON3 dan waktu per kata

Versi 0.56.0 memakai [subtitle_core.py](../../../clipping/subtitle_core.py) untuk membaca JSON3, mengurutkan pembaruan baris, dan menghitung batas kata dalam milidetik. Studio tetap bisa memperkirakan waktu kata yang hilang. Starwish memakai waktu dari YouTube dan menampilkan kalimat utuh bila waktunya tidak cukup untuk karaoke. [Sumber subtitle](README.md#sumber-subtitle-dan-whisper)

### 5T. Waktu bicara untuk kamera dan peredupan panel

Studio dan Starwish versi 0.57.0 memakai [speaker_core.py](../../../clipping/speaker_core.py) untuk menentukan siapa yang berbicara pada suatu waktu. Studio mempertahankan batas akhir inklusif. Di Starwish, pergantian tepat pada satu frame langsung mengikuti giliran baru. Dua giliran yang bertumpuk dari orang yang sama tetap dihitung sebagai satu suara. [Fokus pembicara](README.md#fokus-pembicara-4u-dan-4v)

### 5U. Kontrak Python v1 di workspace

Ketiga profil memakai `ClipRequest`, `ClipResult` dan `ClipError` dari [kontrak bersama](../../../clipping/contracts.py). Tahap akuisisi, rentang manual, pilihan provider, batas waktu dan paket hasil tetap mengikuti runtime Starwish. [Catatan verifikasi](ADAPTER.md) menjelaskan uji CPU dengan input sintetis serta batas pengukuran lokal. Uji platform dicatat terpisah.

## Desain untuk Starwish

- **Gunakan kembali kode proyek.** Gunakan modul transkrip, kurasi, validasi, dan render yang juga dipakai pipeline utama. Kemas modul, font, dan aset yang dibutuhkan dari revisi proyek yang sama beserta lisensi MIT. Agen Starwish menangani masukan job, progres, dan penyerahan hasil. [Pipeline utama](../../../clipping/runner.py) · [Modul render](../../../clipping/studio/)
- **Letakkan pekerjaan pada mesin yang sesuai.** Unduhan dan filter FFmpeg memakai CPU. Encoding H.264 dapat memakai NVENC jika diminta dan tersedia. Whisper memakai T4 dengan VRAM 16 GB pada mesin kerja yang menyediakan 2 CPU dan RAM 8 GB. Uji model Whisper dan scene tracking sebelum menjanjikan performa untuk podcast panjang. [GPU Starwish](https://starwish.ing/docs/gpu)
- **Pertahankan Kaggle sebagai pilihan.** Mode standar memakai Qwen di mesin kerja Starwish. Jika pengguna memilih provider yang diaktifkan pemilik agen, harness mengirim teks untuk dianalisis. Kaggle tetap tersedia untuk eksperimen Studio terpisah. [Provider proyek](../../../docs/providers.md) · [Kredensial Starwish](https://starwish.ing/docs/secrets-and-tool-logins)
- **Uji satu dan beberapa highlight secara terpisah.** Mulai dengan strategi `shortlist` yang sudah dicoba untuk satu highlight. Untuk 2–3 klip, uji jalur `--vllm-chunk-transcript` milik proyek yang membandingkan kandidat dari beberapa bagian dan menyaring interval tumpang-tindih. [Penanganan transkrip panjang](../../../docs/providers.md)
- **Tetapkan format hasil sejak awal.** Pertahankan hasil satu klip yang sudah berfungsi. Untuk beberapa klip, tetapkan nama unik dan manifest berisi ID, rentang sumber, judul, serta nama berkas. Untuk render ulang, pengguna mengirim hasil pilihan bersama URL atau lampiran sumber lagi. Folder sementara job lama tidak menjadi dependensi job baru. [Kontrak job](https://starwish.ing/docs/job-contract.md)

## Urutan uji dan keputusan rilis

Gunakan video YouTube `kR8bhkVAgBY` untuk perbandingan dengan hasil sebelumnya. Sertakan juga MP4 percakapan dengan izin penggunaan dan timestamp yang diketahui, agar masalah akses YouTube bisa dibedakan dari masalah clipping. Gunakan contoh dua pembicara saat masuk ke tahap podcast.

Untuk setiap tahap, catat jangkauan sumber yang diproses, hasil pemeriksaan media, waktu job, puncak pemakaian disk, dan penggunaan provider jika ada. Untuk seleksi AI, cek apakah pembukaan klip menarik, konteks masih jelas, dan akhir kalimat utuh. Setelah target minimum lulus pada input yang mewakili penggunaan nyata, tentukan harga dan batas waktu dari hasil ukur, jalankan tes listing, lalu tinjau publikasi secara terpisah. [Pengujian Starwish](https://starwish.ing/docs/testing.md)
