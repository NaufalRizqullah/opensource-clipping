# Render klip di Starwish

Agen `opensource-clipping` versi `0.21.0` menerima satu URL YouTube untuk memilih 1–3 highlight otomatis, atau 1–3 rentang waktu pilihan pengguna untuk YouTube maupun MP4. Secara default, setiap klip mengambil bagian tengah gambar sesuai rasio yang dipilih (default vertikal 1080 × 1920), memakai suara sumber jika tersedia, dan menampilkan subtitle saat ada teks pada rentang tersebut. [Manifest agen](opensource-clipping/agent.yaml)

Untuk menyisipkan B-roll, lampirkan MP4 pendamping dan sertakan `"broll": {"file": "monitor-igd.mp4", "duration": 4}` di parameter job. Nama file harus cocok dengan lampiran. Agen memakai 3, 4 (default), atau 5 detik pertama dan menempatkannya di tengah bagian utama setiap klip setelah pemangkasan jeda. Hook diputar lebih dulu. Suara dan subtitle podcast berlanjut selama sisipan. Waktu sisipan di MP4 akhir tercatat di `metadata.json` pada `broll.start_seconds` dan `broll.end_seconds`. B-roll mati jika parameter dihilangkan.

Untuk memilih posisi berdasarkan dialog, tambahkan `"placement": "qwen"` dan `"description": "Ilustrasi monitor pasien di IGD"` pada objek `broll`. Paket lengkap memilih dari jendela dialog pada bagian utama yang sudah dipangkas. Jika dipakai, metadata mencatat dialog terpilih dan waktu sisipan pada MP4 akhir, termasuk durasi hook. Jika tidak ada dialog yang cocok, metadata mencatat `applied: false` dan alasannya. Paket manual mendukung posisi tengah.

### Build untuk rentang manual

Untuk merender 1–3 rentang yang sudah diketahui, jalankan `python starwish/build_manual.py <direktori-baru>` dari akar repo (memerlukan PyYAML). Gunakan direktori hasil sebagai paket `starwish doctor` dan `starwish dev`. Profil T4 ini memasang FFmpeg, font Studio, dan Whisper medium dengan CTranslate2 serta pustaka CUDA. Paket tidak mengunduh Qwen, vLLM, atau PyTorch. Isi `params.ranges` untuk setiap job. Tiap rentang dapat menyertakan `title` dan `font_style`. Untuk pemilihan otomatis, gunakan paket utama di `starwish/opensource-clipping`.

## Apa yang dikirim dan diterima pelanggan?

Pilih satu sumber yang Anda berhak proses. Waktu mulai dan akhir setiap klip dihitung dari awal video. Video harus mencakup semua rentang yang Anda minta.

| Sumber | Cara mengirim |
| --- | --- |
| MP4 | Lampirkan satu file MP4. Jika parameter kosong, rentangnya 0,2–59,6 detik. |
| YouTube publik | Kirim `{"youtube_url": "https://www.youtube.com/watch?v=kR8bhkVAgBY"}` melalui kolom `params`. Akses bergantung pada YouTube. Jika YouTube meminta login dari IP pusat data, gunakan lampiran MP4. |

Agen memilih resolusi sumber tertinggi dengan audio sampai 1080p secara default. Sebelum mengunduh, tool membandingkan ukuran sumber dan kebutuhan ruang sementara dengan sisa disk. Jika 720p melebihi kapasitas dan 480p muat, agen mengambil 480p. Log CPU mencatat ukuran dalam byte, dasar pengukuran, dan format yang dipilih. Untuk 2K gunakan `"source_height": 1440` dan untuk 4K gunakan `"source_height": 2160` bersama `youtube_url`. Batas dihitung pada sisi pendek gambar. Parameter `ratio` berlaku untuk semua MP4 dan thumbnail dalam satu job. Pada resolusi ekspor default 1080p, ukurannya adalah `9:16` (1080 × 1920, default), `16:9` (1920 × 1080), `1:1` (1080 × 1080), `4:5` (1080 × 1350), atau `3:4` (1080 × 1440). Untuk ekspor yang lebih kecil, isi `render_height` dengan 720, 480, atau 360. Nilainya mengatur sisi pendek hasil, terpisah dari resolusi unduhan YouTube. Waktu subtitle SRT tetap relatif terhadap awal klip. Audio boleh tersedia terpisah. Pada resolusi sama, agen mengutamakan MP4. Sumber dalam kontainer lain dikonversi menjadi MP4 untuk render. Log tool mencatat resolusi, kontainer, dan codec yang ditawarkan dan dipilih, status runtime JavaScript, versi yt-dlp dan EJS, serta kategori warning yang disaring.

### Cookie untuk sumber YouTube

Tool privat menggunakan yt-dlp 2026.11.23 dan Deno 2.9.8 yang diverifikasi dengan SHA-256 seperti di Kaggle. Log mencatat apakah yt-dlp memiliki header cookie untuk URL video. Isi cookie tetap berada di tool privat.

Tool memverifikasi sertifikat TLS dan nama host saat mengambil video dan subtitle. Versi `0.5.2` memakai CA sistem dan bundle CA yang diberikan oleh lingkungan tool Starwish. Jika verifikasi gagal, log menampilkan kode verifikasi OpenSSL bila tersedia.

Jika FFmpeg gagal saat menyiapkan sumber, lihat hasil tool `youtube-source` di log job. Mulai versi `0.5.3`, log menampilkan kode keluar proses bila tersedia, pesan standar FFmpeg yang dikenali, ukuran berkas media sementara, dan sisa ruang disk saat gagal. Penyaring membuang teks bebas yang dapat memuat cookie atau URL bertanda tangan.

Pemilik agen menyediakan satu kredensial file Starwish bernama `OSC_YOUTUBE_COOKIES` berupa ekspor Netscape. Tool privat `youtube-source` memakai sesi itu untuk mengunduh video publik dan mengambil subtitle. Tool memfilter cookie berdasarkan domain YouTube dan masa berlaku. T4 menerima MP4 serta teks dan waktu subtitle. Permintaan pengguna cukup memuat URL. Cookie berlaku pada akun pembuat agen dan dapat digunakan oleh job yang memakai tool tersebut. Starwish memeriksa ketersediaan kredensial saat menyiapkan agen, termasuk bila pengujian tertentu memakai lampiran MP4.

Simpan ekspor di luar folder agen. Daftarkan melalui `starwish credentials file OSC_YOUTUBE_COOKIES /path/to/youtube_cookies.txt --agent ./starwish/opensource-clipping --yes`. Jika CLI masih melihat manifest versi lama, jalankan `dev` untuk mendaftarkan manifest terbaru, lalu daftarkan kredensial setelah CLI meminta file. Untuk satu percobaan, hapus salinan vault sesudah job selesai dengan `starwish credentials remove OSC_YOUTUBE_COOKIES`. YouTube tetap dapat menolak sesi yang kedaluwarsa atau akses dari pusat data. [Kredensial file Starwish](https://starwish.ing/docs/secrets-and-tool-logins.md)

### Memilih 1–3 highlight secara otomatis

Kirim satu URL di `params`. Parameter `clips` menerima bilangan bulat 1–3 dan defaultnya 1. Gunakan `ranges` tersendiri untuk mode manual.

```json
{"youtube_url": "https://www.youtube.com/watch?v=mewsIHj4xmw", "clips": 3}
```

Agen mengunduh video penuh satu kali. Ia menggunakan caption YouTube bila tersedia dan menjalankan Whisper medium pada audio penuh bila perlu. Qwen3-4B-GGUF Q4_K_M melalui llama.cpp membaca seluruh transkrip di T4 Starwish dengan batas 16.384 token per permintaan. Transkrip panjang dibagi pada batas subtitle dengan sebagian teks yang sama di dua bagian berurutan. Qwen menominasikan hingga sejumlah `clips` rentang berdurasi 20–60 detik di setiap bagian. Agen memeringkat semua kandidat menurut skor, menyaring rentang yang bertumpuk, lalu meminta judul dan alasan untuk setiap pilihan. Bila tidak ada ucapan atau durasi sumber terlalu pendek untuk menghasilkan kandidat, job melaporkan kegagalan. [Kode seleksi](opensource-clipping/highlight.py)

Untuk meninjau hasil, putar `clip.mp4` dengan audio sumber dan buka `clip.srt` untuk melihat waktu subtitle relatif terhadap klip. Pasangan kedua dan ketiga memakai akhiran `_2` dan `_3`. `metadata.json` mencatat `requested_clips`, `returned_clips`, dan `shortfall_reason` jika kandidat terpisah lebih sedikit dari permintaan. Setiap entri `clips` memuat `rank`, `start_seconds`, `end_seconds`, `title`, `reason`, `viral_score` dan `windows_evaluated`. Waktu mulai dan akhir mengacu pada video sumber. Skor adalah penilaian model. `transcript.json` memuat teks yang digunakan dengan `coverage: "full_source"`.

### Merender rentang pilihan sendiri

Contoh `params` berikut mengambil 45 detik di menit keenam dari video YouTube.

```json
{
  "youtube_url": "https://www.youtube.com/watch?v=kR8bhkVAgBY",
  "ranges": [{"start": "06:00", "end": "06:45"}]
}
```

Isi `ranges` dengan satu sampai tiga pasangan `start` dan `end`. Keduanya menerima angka dalam detik (misalnya `360` dan `405`) atau teks dalam format `MM:SS` dan `HH:MM:SS`, dengan pecahan detik opsional seperti `"06:00.5"`. Nilai awal minimal nol dan nilai akhir harus lebih besar. Untuk mengulang hasil URL dari versi lama, kirim `"ranges": [{"start": 0.2, "end": 59.6}]`.

Klip pertama mendapat nama `clip.mp4` dan `thumbnail.jpg`. Klip berikutnya memakai akhiran `_2` dan `_3` sesuai urutan permintaan. Setiap entri dalam `metadata.json` mencatat nama file, waktu sumber, dimensi, audio, `font_style`, dan `thumbnail_title`. [Manifest agen](opensource-clipping/agent.yaml)

### Pelacakan wajah untuk podcast

Untuk gameplay, biarkan `face_tracking` mati (default). Untuk podcast, kirim `"ratio": "9:16", "face_tracking": true`. Agen memeriksa wajah empat kali per detik dengan BlazeFace di CPU. Jika hasil dari gambar lebar meragukan, agen memeriksa potongan gambar pada skala yang lebih dekat. Kamera memilih wajah dengan mempertimbangkan keyakinan detektor dan ukuran wajah. Saat dua wajah sama-sama meyakinkan dan ukurannya mirip, kamera cenderung mengikuti orang yang sedang berada dalam crop. Jika target hilang, kamera menahan posisi sebentar lalu kembali perlahan ke tengah. Klip tanpa target memakai crop tengah sepanjang video.

Tracking ini memakai satu crop 9:16 untuk rentang manual maupun hasil Qwen. Di Studio, tata letak dua panel (`--split-screen`) dan perpindahan berdasarkan suara (`--camera-switch`) merupakan mode tersendiri. Hook dan thumbnail agen memakai posisi dari waktu sumber yang sama. SRT dan audio tetap mengikuti waktu klip. Dalam metadata, `samples_with_face` menghitung sampel dengan target yang dipilih dan `framing` menunjukkan `face` atau `center` saat opsi aktif.

Untuk mengaktifkan **dynamic split** pada semua rentang atau highlight otomatis, kirim `{"ratio":"9:16","dynamic_split":true}`. Default-nya mati. Satu wajah memakai seluruh frame. Saat dua wajah atau lebih terdeteksi, agen mengambil dua wajah utama berdasarkan ukuran dari deteksi yang meyakinkan. Di antara keduanya, wajah kiri mengisi panel atas dan wajah kanan panel bawah. Jika wajah sesaat hilang, kedua panel ditahan sebentar. Pergantian adegan memicu pemeriksaan langsung. Mode ini bekerja di CPU tanpa token atau identifikasi suara. Jika kedua opsi aktif, `dynamic_split` menentukan layout, termasuk untuk hook dan thumbnail.

Aturan perpindahan layout berasal dari `clipping/studio/visual_layout.py`. Paket agen menyertakan salinannya untuk build mandiri. Tes memeriksa bahwa kedua berkas identik.

Saat crop bergerak, agen menghitung posisi di setiap frame 30 fps di antara dua sampel wajah dalam satu adegan. Saat kamera sumber berganti atau jumlah panel berubah, frame pertama langsung memakai posisi baru. Hook dan thumbnail menggunakan posisi pada waktu yang sama di sumber.

Parameter `track_deadzone` menentukan seberapa jauh wajah boleh bergerak sebelum crop ikut bergeser dalam mode `dynamic_split`. Nilainya 0–1, dengan default `0.08` (8% lebar crop penuh 9:16 pada kedua sumbu). Pada sumber 1920 × 1080, ini sekitar 49 piksel. Naikkan untuk kamera yang lebih tenang atau turunkan agar kamera merespons lebih cepat.

### Pratinjau lokal potongan jeda

Pada paket lengkap, `"silence_trim": true` mengaktifkan pemilihan segmen oleh Qwen untuk rentang manual maupun highlight otomatis. Default-nya `false`. FFmpeg mencari jeda internal minimal 0,50 detik di bawah −32 dB. Qwen membaca dialog di sekitar setiap jeda dan memilih bagian yang dipertahankan. Batas potong menyisakan sedikit suara ruangan di kedua sisi. Bila tidak ada kandidat, klip diputar utuh. Hook tetap utuh dan BGM mengikuti durasi akhir.

Di metadata, `keep_segments` memuat `start_time` dan `end_time` dalam detik dari awal video sumber. SRT memakai waktu klip hasil edit. Paket render manual ringan tidak menyertakan Qwen.

Untuk membandingkan satu sambungan, gunakan MP4 dan SRT dari render yang sama. Dari akar repositori, jalankan `python starwish/preview_pause.py clip.mp4 clip.srt preview --cut 25.400 25.900`. Perintah ini memakai FFmpeg dengan libx264 dan FFprobe lokal. Waktu dihitung dari awal klip dan dibulatkan ke frame 30 fps terdekat. Folder keluaran baru berisi `clip.mp4` dan `clip.srt`. Crop dan subtitle tertanam mengikuti frame yang dipertahankan. Audio dan waktu SRT ikut dipotong pada batas yang sama.

### Cuplikan pembuka

Untuk menambahkan cuplikan pembuka (*hook*), sertakan `"hook": {"start": "00:43.201", "end": "00:45.801"}` dalam parameter job. Waktu dihitung dari awal setiap klip terpilih. Rentang harus muat di setiap klip dan berdurasi minimal satu frame pada 30 fps. Tanpa parameter ini, video langsung memutar adegan utama.

Contoh tersebut menambahkan 2,6 detik dari klip yang sama. Empat frame terakhir pembuka menampilkan efek glitch, lalu klip diputar utuh dari awal. Audio asli, subtitle tertanam dan SRT mengikuti urutan ini. Durasi pembuka dibulatkan ke frame terdekat dan dicatat di `hook.duration_seconds` pada metadata. Musik, bila diaktifkan, berjalan terus melewati sambungan.

Untuk pembuka otomatis pada paket lengkap, gunakan `"hook_v2": true` dan hilangkan parameter `hook`. Qwen menilai kutipan bersama dan menyusun hingga tiga momen dengan gagasan berbeda. Setiap cuplikan berdurasi 3–6 detik. Sisakan minimal satu detik waktu sumber antarcuplikan. Kutipan yang hampir sama hanya dipakai sekali. Agen menggabungkan entri subtitle yang berdekatan dan dapat memecah entri panjang pada batas kata. Setelah setiap cuplikan, termasuk sebelum klip utama, muncul layar putih penuh selama empat frame pada 30 fps (sekitar 0,13 detik). Setiap kilatan disertai efek suara pendek bernada naik. Dialog dan subtitle berlanjut sesudahnya. Jika `silence_trim` juga aktif, pemangkasan jeda hanya berlaku untuk bagian utama.

Secara default `hook_v2` mati. Pada setiap klip, `metadata.json` mencatat urutan, teks dan rentang waktu relatif terhadap awal klip di `hook_v2.items`. Jika hanya satu atau dua momen memenuhi syarat, hanya momen itu yang diputar. Jika tidak ada, video langsung masuk ke bagian utama. Kekurangan jumlah momen dicatat di `hook_v2.reason`. SRT memakai waktu pemutaran MP4 termasuk pembuka.

### Musik latar

Musik nonaktif secara default (`"bgm_mode": "off"`). Pilih `"background"` untuk musik dengan volume tetap atau `"ducking"` untuk mengecilkan musik ketika audio sumber menguat. Keduanya memakai `alex-morgan-background-music-545525.mp3` dari koleksi Studio dengan volume dasar 25%. Musik dimulai dari awal trek pada setiap klip dan diulang bila perlu. Pada video tanpa suara, kedua mode hanya memutar musik. Parameter berlaku juga untuk klip yang dipilih Qwen.

### Preset subtitle dan thumbnail berjudul

`subtitle_mode` mengatur tampilan subtitle di semua MP4 dalam satu job, termasuk bagian hook. Pilih `karaoke` (default) untuk menyorot kata yang sedang diucapkan, `plain` untuk teks statis dengan preset font yang sama, atau `off` untuk video tanpa subtitle tertanam. Bila sumber hanya menyediakan waktu per kalimat, karaoke menampilkan teks statis. Ketiga mode menghasilkan SRT dengan teks dan waktu yang sama bila klip berisi caption.

Untuk memberi watermark pada seluruh MP4, sertakan `"watermark": {"text": "OpenSource Clipping", "position": "top-right", "opacity": 40}` di parameter job. Contoh ini menghasilkan teks putih yang 60% transparan. `opacity` menerima bilangan bulat 1–100 dan defaultnya 70. Garis tepi mengikuti opasitas teks. Watermark menerima satu baris hingga 80 karakter dan hanya diterapkan bila diisi. Posisi default kanan atas. Sembilan pilihan posisi tercantum di manifest. SRT dan thumbnail dibuat terpisah.

`font_style` berlaku untuk seluruh job. Defaultnya `CLASSIC`. Preset `HORMOZI` memakai Montserrat dan `CINEMATIC` memakai Roboto. Keduanya mengikuti karaoke standar Studio. Pada video vertikal 720 × 1280, ukuran font ASS adalah 60 dan margin bawah 300. Kata aktif disorot kuning selama waktu kata dari sumber. Judul thumbnail memakai Anton atau Bebas Neue sesuai preset. File SRT menggunakan teks biasa dan waktu relatif terhadap klip.

Pada mode otomatis, Qwen memberi judul untuk setiap thumbnail. Untuk merender ulang, salin waktu dan judul dari metadata hasil sebelumnya ke `ranges`. Satu rentang dapat mengganti preset job. Thumbnail berjudul mengambil frame sumber pada detik ke-5 atau pertengahan klip, mana yang lebih awal, lalu menambahkan lapisan gelap dan judul. Rentang tanpa judul mendapat thumbnail frame pertama.

```json
{
  "youtube_url": "https://www.youtube.com/watch?v=mewsIHj4xmw",
  "font_style": "HORMOZI",
  "ranges": [
    {"start": 788.699, "end": 818.699, "title": "I'm So Ready"},
    {"start": 1212.418, "end": 1245.605, "title": "Overwhelmed Reaction", "font_style": "CINEMATIC"}
  ]
}
```

## Subtitle, transkrip, dan sinkronisasi

Sejak versi `0.4.1`, agen membersihkan caption YouTube sebelum membuat transkrip, SRT, dan subtitle pada video. Tanda pembicara seperti `>>`, label seperti `[screaming]` dan `[ __ ]`, serta simbol musik dihapus. Waktu kata mengikuti penanda asli YouTube bila tersedia.

Agen mengambil caption YouTube untuk seluruh video dan mengutamakan bahasa asli, dengan pilihan track manual atau otomatis. Anda bisa menambahkan `"subtitle_language": "id"` atau `"en"` pada `params` untuk menyatakan bahasa yang diinginkan. Saat perlu transkripsi, kode ini menjadi petunjuk bahasa ucapan untuk Whisper. Bila tidak diisi, Whisper mendeteksi bahasanya.

Untuk MP4 bersuara atau video YouTube tanpa caption yang bisa dipakai, Faster-Whisper `medium` multibahasa memakai `device=auto` dan `float16` saat CUDA terdeteksi. Pada mesin yang hanya menyediakan CPU, Whisper memakai `int8`. Agen mentranskripsi audio penuh bila tidak tersedia track subtitle. Jika satu rentang yang bersuara tidak tercakup caption YouTube, agen mencoba Whisper untuk rentang itu. Klip tanpa teks yang terdeteksi tetap dapat diputar. [Pemilihan sumber](opensource-clipping/workspace_job.py)

| Hasil | Cara membacanya |
| --- | --- |
| MP4 dan SRT | Subtitle ditanam pada gambar agar langsung terlihat saat MP4 diputar. Klip dengan subtitle juga mendapat `clip.srt`, `clip_2.srt` atau `clip_3.srt`. Waktu SRT dihitung dari awal **klip**. Kata dengan penanda waktu dapat disorot sebagai karaoke. |
| `transcript.json` | Waktu dalam detik dihitung dari awal **video sumber**. `source` dan `language` menjelaskan asal teks. `coverage` bernilai `full_source` untuk job versi ini. `supplements` berisi hasil tambahan untuk rentang tertentu. |
| `metadata.json` | Untuk setiap klip, periksa `caption_source` (`youtube_manual`, `youtube_auto`, `whisper_cuda`, `whisper_cpu` atau `none`), `caption_language` dan nama SRT pada `subtitle`. `caption_count` menghitung entri yang tertulis di SRT setelah pembulatan ke milidetik. `word_timed_cues` menghitung berapa di antaranya yang memiliki waktu per kata. |

Untuk memeriksa sinkronisasi, putar MP4 dan cocokkan awal kata yang terdengar dengan teks di awal, tengah, dan akhir klip. Misalnya, kalimat yang mulai pada 06:03 di video sumber seharusnya tampil sekitar 00:03 pada klip 06:00–06:45. Isi SRT bisa diperiksa terpisah dari MP4.

Untuk meminta tepat 1080p, gunakan `"source_height": 1080, "exact_source_height": true`. Tool mengirim MP4 dalam bagian berurutan hingga 32 MiB. Workspace menggabungkan bagian itu dan mencocokkan ukuran serta SHA-256 sebelum membaca transkrip. Jika resolusi yang diminta tidak muat, permintaan berhenti. Tanpa opsi tersebut, agen tetap memilih resolusi tertinggi yang muat di bawah atau sama dengan batas.

## Bagaimana Starwish menjalankannya?

1. Pelanggan mengirim permintaan dan sumber video. Starwish menyiapkan dua mesin virtual untuk job tersebut. [Kontrak job](https://starwish.ing/docs/job-contract.md)
2. Di mesin pengendali, [harness Python](opensource-clipping/harness.py) membaca parameter permintaan. Starwish memberikan token internal untuk job itu agar harness dapat memanggil `run_command` di mesin kerja. Pelanggan dan pemilik agen tidak perlu memasukkan API key model.
3. Manifest meminta NVIDIA T4 dengan VRAM 16 GB. Mesin kerja membaca MP4 dari `/job/input/` atau membaca video penuh hasil unduhan tool privat dari `/job/tool-output/`. Whisper dan Qwen memakai GPU secara bergantian. FFmpeg merender pada CPU dan memeriksa durasi, format serta kemampuan dekode hasil. [Program mesin kerja](opensource-clipping/workspace_job.py) · [Spesifikasi GPU](https://starwish.ing/docs/gpu)
4. Starwish memeriksa hasil di `/job/output/` untuk menentukan penyelesaian job. Setelah agen terbit, pelanggan dapat memesannya dengan harga dalam *stars* dan batas waktu yang tercantum pada listing. [Kontrak hasil](https://starwish.ing/docs/job-contract.md)

## Dependensi, akses, dan isi paket

Pengendali memakai pustaka standar Python. Saat Starwish membangun mesin kerja, manifest memasang FFmpeg, ffprobe, font subtitle dan Faster-Whisper. Build tool privat memasang yt-dlp dan FFmpeg untuk sumber YouTube. Build memakai satu salinan pustaka CUDA untuk Whisper dan llama.cpp. Model Whisper medium, berkas Qwen GGUF 2,50 GB dan biner llama.cpp diambil dari rilis tetap dan diperiksa dengan SHA-256. Setup otomatis mencatat pemakaian disk dan berhenti jika melebihi 14 GB (desimal). Build juga mengambil modul shortlist proyek dari revisi GitHub yang dipatok. Saat job berjalan, model dimuat dari disk dan transkrip dianalisis di mesin kerja. Akses jaringan saat job diperlukan untuk mengambil sumber YouTube. [Resep build](opensource-clipping/agent.yaml)

Folder yang diajukan untuk unggah hanya `starwish/opensource-clipping/`. [Daftar file paket](opensource-clipping/.starwishignore) mencakup manifest, instruksi, program Python termasuk pembaca rentang waktu, video uji sintetis, dan [salinan lisensi MIT proyek](opensource-clipping/LICENSE). Starwish menyediakan GPU untuk seluruh job. Agen dapat memproses lampiran tanpa API key, cookies, atau Kaggle.

## Urutan uji setelah Anda menyetujui instalasi dan unggah

1. Pasang CLI `starwish` di Linux atau WSL pada Windows. Untuk alur listing, dokumentasi meminta login akun Starwish melalui browser dengan izin `hire,publish,credentials`. Ini otorisasi akun untuk CLI. [Panduan CLI resmi](https://starwish.ing/agent.md)
2. Dari root repositori, periksa manifest dan keberadaan file uji secara lokal.

   ```sh
   starwish doctor ./starwish/opensource-clipping --json
   ```

3. Jalankan satu job pengembangan pada workspace T4 Starwish dengan [video sintetis 60 detik](opensource-clipping/fixtures/color-bars.mp4). Perintah ini mengirim paket agen dan input ke Starwish. Putar hasilnya, periksa bahwa pola warna bergerak, lalu cocokkan gambar awal dan durasinya dengan metadata. Untuk memeriksa Whisper, gunakan MP4 tahap 1 berdurasi 45 detik, kirim tanpa URL dengan rentang 0 hingga 45. Periksa audio, SRT, nilai `caption_source=whisper_cuda`, dan baris `Whisper medium: cuda, float16` di log. Opsi URL YouTube dapat dicoba terpisah agar kegagalan akses sumber mudah dibedakan dari kegagalan render.

   ```sh
   starwish dev ./starwish/opensource-clipping "Render the default portrait clip" --file ./starwish/opensource-clipping/fixtures/color-bars.mp4 --json
   ```

   Untuk menguji seleksi otomatis, simpan contoh JSON yang hanya berisi `youtube_url` sebagai `params.json` di luar folder paket. Jalankan `starwish dev ./starwish/opensource-clipping "Select one highlight" --params @params.json --json`. Periksa `selection_mode=automatic`, judul, alasan, durasi 20–60 detik dan jumlah bagian yang dinilai di metadata. Cocokkan adegan awal dan akhir dengan waktu video sumber. Untuk uji manual, isi juga `ranges` dan gunakan perintah yang sama.

   Starwish menunggu T4 hingga 5 menit. Jika T4 tidak tersedia, job berakhir sebelum agen berjalan. Kuota GPU pengembang adalah 50 menit per bulan dengan batas 10 menit GPU per job. [Panduan GPU](https://starwish.ing/docs/gpu)

   Jika render gagal, jalankan `starwish logs <job_id> --json` untuk melihat tahap yang gagal, kode keluar, dan bagian akhir pesan error FFmpeg. Jika Starwish mengembalikan `relay.malformed` untuk perintah render, harness memeriksa status perintah yang sama sampai batas waktu perintah semula. Log membedakan tahap verifikasi sumber, pembacaan subtitle, seleksi Qwen, dan render tiap klip. Job hanya dianggap selesai jika workspace mengonfirmasi proses render berhasil.

4. Setelah 2–3 run, gunakan `starwish price` untuk melihat hasil pengukuran. Pemilik menentukan harga dan batas waktu. Keduanya masih `TODO` di manifest. Untuk memeriksa versi tersebut, jalankan `starwish test ./starwish/opensource-clipping --json` setelah kedua nilai terisi. Starwish menilai hasil terhadap kriteria `must` di manifest. [Prosedur pengujian](https://starwish.ing/docs/testing.md)
5. Publikasi memerlukan persetujuan tersendiri. Perintah `starwish publish` menjalankan kembali suite dan memasang versi di marketplace jika semua uji lulus. [Proses publikasi](https://starwish.ing/docs/build-an-agent.md)
