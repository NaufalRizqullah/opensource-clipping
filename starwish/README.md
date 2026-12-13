# Render klip di Starwish

Agen `opensource-clipping` versi `0.37.0` menerima satu URL YouTube untuk memilih 1–3 highlight otomatis, atau 1–3 rentang waktu pilihan pengguna untuk YouTube maupun MP4. Secara default, setiap klip mengambil bagian tengah gambar sesuai rasio yang dipilih (default vertikal 1080 × 1920), memakai suara sumber jika tersedia, dan menampilkan subtitle saat ada teks pada rentang tersebut. [Manifest agen](opensource-clipping/agent.yaml) · [Roadmap 4S–4Y](ROADMAP.md#rincian-tahap-4s-sampai-4y)

Untuk menyisipkan B-roll, lampirkan MP4 pendamping dan sertakan `"broll": {"file": "monitor-igd.mp4", "duration": 4}` di parameter job. Nama file harus cocok dengan lampiran. Agen memakai 3, 4 (default), atau 5 detik pertama dan menempatkannya di tengah bagian utama setiap klip setelah pemangkasan jeda. Hook diputar lebih dulu. Suara dan subtitle podcast berlanjut selama sisipan. Waktu sisipan di MP4 akhir tercatat di `metadata.json` pada `broll.start_seconds` dan `broll.end_seconds`. B-roll mati jika parameter dihilangkan.

Untuk memilih posisi berdasarkan dialog, tambahkan `"placement": "qwen"` dan `"description": "Ilustrasi monitor pasien di IGD"` pada objek `broll`. Paket lengkap memilih dari jendela dialog pada bagian utama yang sudah dipangkas. Jika dipakai, metadata mencatat dialog terpilih dan waktu sisipan pada MP4 akhir, termasuk durasi hook. Jika tidak ada dialog yang cocok, metadata mencatat `applied: false` dan alasannya. Paket manual mendukung posisi tengah.

### Draf YouTube dan TikTok

Paket lengkap membuat draf untuk setiap highlight yang dipilih otomatis oleh Qwen. Kirim `"social_metadata": false` untuk melewatinya. Untuk rentang manual atau MP4, aktifkan secara eksplisit seperti contoh berikut.

```json
{
  "params": {
    "youtube_url": "https://www.youtube.com/watch?v=D5MnF6tq8ao",
    "ranges": [{"start": "03:12", "end": "03:52"}],
    "social_metadata": true
  }
}
```

Unduh `metadata_preview.json` untuk meninjau draf sesuai urutan video. Setiap entri memuat nama MP4, peringkat dan rentang waktu pada sumber. Kolom berikut juga disimpan per klip di `metadata.json`.

| Platform | Kolom |
|---|---|
| YouTube | `youtube_title_final`, `youtube_description_final` dalam bahasa Inggris dan `youtube_tags_final` berisi 5–8 tag |
| TikTok Inggris | `tiktok_caption_final` |
| TikTok Indonesia | `tiktok_title_id_final`, `tiktok_caption_id_final` |

Qwen membaca dialog klip. [Modul metadata Studio](../clipping/metadata.py) merapikan teks dan tag, menambahkan 2–3 hashtag dan mencantumkan sumber YouTube bila ada. Judul thumbnail tetap mengikuti pilihan klip. Periksa isi, bahasa dan kecocokan dengan dialog sebelum digunakan. Jika klip tidak memiliki dialog atau draf gagal divalidasi, periksa `social_metadata_warnings` pada klip tersebut. Video tetap bisa diunduh. Agen tidak mengunggah konten ke platform mana pun.

Saat `reuse` aktif, hilangkan parameter `social_metadata`. Paket lengkap maupun manual mempertahankan draf dalam metadata lama tanpa memanggil model. Jika belum ada draf, gunakan paket lengkap dengan rentang manual dan `"social_metadata": true` untuk membuatnya.

### Render ulang dari analisis tersimpan

Untuk mengganti gaya subtitle tanpa menjalankan Qwen atau Whisper lagi, lampirkan MP4 sumber asli, `metadata.json` dan `transcript.json` dari render yang sama. Jika ada B-roll yang dipakai, lampirkan juga MP4 tersebut dengan nama yang sama. Pastikan awal video dan waktunya sama dengan sumber sebelumnya. MP4 hasil render sudah memuat hook dan potongan sehingga tidak cocok sebagai sumber.

```json
{"params": {"reuse": true, "font_style": "CINEMATIC"}}
```

Mode ini tersedia di paket lengkap dan manual. Agen mempertahankan urutan klip, judul, waktu kata, hook, jeda yang dipangkas, dan posisi B-roll. Pengaturan yang tidak dikirim mengikuti setiap klip sebelumnya. Anda dapat mengganti `font_style`, `subtitle_mode`, `advanced_text`, `advanced_text_hook`, `typography_plan`, `ratio`, `render_height`, `video_encoder`, `video_sharpen`, `edge_glow`, `edge_glow_mode`, `watermark`, `bgm_mode`, `bgm_track`, `bgm_volume_percent`, `bgm_normalize`, `face_tracking`, `dynamic_split`, dan `track_deadzone`. Pelacakan wajah dihitung ulang saat aktif. Saat beralih dari 9:16 ke rasio lain, matikan pelacakan dan split.

Saat `reuse` aktif, jangan kirim `youtube_url`, `ranges`, `clips`, atau pengaturan analisis. Agen berhenti jika berkas wajib hilang atau jumlah entri subtitle berbeda. `analysis_reused: true` menandai hasil render ulang. `caption_source` dan nama model menunjukkan asal analisis lama. Jika `reuse` tidak dikirim, agen memproses sumber seperti biasa.

### Build untuk rentang manual

Untuk merender 1–3 rentang yang sudah diketahui, jalankan `python starwish/build_manual.py <direktori-baru>` dari akar repo (memerlukan PyYAML). Gunakan direktori hasil sebagai paket `starwish doctor` dan `starwish dev`. Profil T4 ini memasang FFmpeg, font Studio, dan Whisper medium dengan CTranslate2 serta pustaka CUDA. Paket tidak mengunduh Qwen, vLLM, atau PyTorch. Isi `params.ranges` kecuali saat `reuse` aktif. Tiap rentang dapat menyertakan `title` dan `font_style`. Untuk pemilihan otomatis, gunakan paket utama di `starwish/opensource-clipping`.

## Apa yang dikirim dan diterima pelanggan?

Pilih satu sumber yang Anda berhak proses. Waktu mulai dan akhir setiap klip dihitung dari awal video. Video harus mencakup semua rentang yang Anda minta.

| Sumber | Cara mengirim |
| --- | --- |
| MP4 | Lampirkan satu file MP4. Jika parameter kosong, rentangnya 0,2–59,6 detik. |
| YouTube publik | Kirim `{"youtube_url": "https://www.youtube.com/watch?v=kR8bhkVAgBY"}` melalui kolom `params`. Akses bergantung pada YouTube. Jika YouTube meminta login dari IP pusat data, gunakan lampiran MP4. |

Agen memilih resolusi sumber tertinggi dengan audio sampai 1080p secara default. Sebelum mengunduh, tool membandingkan ukuran sumber dan kebutuhan ruang sementara dengan sisa disk. Jika 720p melebihi kapasitas dan 480p muat, agen mengambil 480p. Log CPU mencatat ukuran dalam byte, dasar pengukuran, dan format yang dipilih. Untuk 2K gunakan `"source_height": 1440` dan untuk 4K gunakan `"source_height": 2160` bersama `youtube_url`. Batas dihitung pada sisi pendek gambar. Parameter `ratio` berlaku untuk semua MP4 dan thumbnail dalam satu job. Pada resolusi ekspor default 1080p, ukurannya adalah `9:16` (1080 × 1920, default), `16:9` (1920 × 1080), `1:1` (1080 × 1080), `4:5` (1080 × 1350), atau `3:4` (1080 × 1440). Gunakan `render_height` untuk memilih [resolusi ekspor](#kualitas-ekspor) secara terpisah dari resolusi unduhan YouTube. Waktu subtitle SRT tetap relatif terhadap awal klip. Audio boleh tersedia terpisah. Pada resolusi sama, agen mengutamakan MP4. Sumber dalam kontainer lain dikonversi menjadi MP4 untuk render. Log tool mencatat resolusi, kontainer, dan codec yang ditawarkan dan dipilih, status runtime JavaScript, versi yt-dlp dan EJS, serta kategori warning yang disaring.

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

### Kualitas ekspor

Paket lengkap dan manual memakai `libx264` di CPU secara default. Untuk meminta encoding H.264 di GPU NVIDIA, tambahkan `"video_encoder": "nvenc"` ke `params`. Opsi ini hanya berlaku untuk encoding video MP4. Filter gambar dan pemrosesan audio tetap memakai CPU.

| Parameter | Bawaan | Penggunaan |
|---|---|---|
| `video_encoder` | `"cpu"` | Pilih `"cpu"` untuk libx264 atau `"nvenc"` untuk h264_nvenc dengan preset `p1` dan CQ 23. |
| `render_height` | `1080` | Sisi pendek MP4 dan thumbnail JPEG. Pilih `360`, `480`, `720`, `1080`, `1440`, `2160` atau `"source"` untuk mengikuti sisi pendek video masukan. |
| `video_crf` | `20` | Kualitas libx264 (0–51). Nilai 0 memilih CPU untuk kompresi lossless dan mengharuskan `video_bitrate` bernilai `"off"`. |
| `video_preset` | `auto` | Preset libx264 dari `ultrafast` hingga `veryslow`. Pilihan `auto` memakai `veryfast`. Berlaku juga saat beralih ke CPU. |
| `video_bitrate` | `"off"` | Tanpa batas tambahan. Pilih `auto` atau masukkan batas berupa angka bulat dan satuan, misalnya `8M` atau `1500k`. |
| `video_scale_algo` | `auto` | Mempertahankan filter bawaan FFmpeg. Pilih `lanczos`, `bicubic`, `bilinear`, atau `area` untuk mengubah cara gambar diubah ukurannya pada video, hook, panel split, B-roll, dan thumbnail. |

Jika FFmpeg melaporkan NVENC tidak tersedia, agen mengulang encoding klip dengan libx264 tanpa mengulang analisis. Tiap klip di `metadata.json` mencatat pilihan `video_encoder`, hasil `video_encoder_used` (`h264_nvenc` atau `libx264`) dan alasan `video_encoder_fallback` bila beralih ke CPU. Mode `reuse` mengikuti pilihan yang disimpan. Dukungan NVENC di workspace Starwish belum diuji.

Pada rasio `9:16`, pilihan `1440` menghasilkan 1440 × 2560 dan `2160` menghasilkan 2160 × 3840. Pilihan `"source"` mengikuti MP4 yang benar-benar tersedia dan tetap menerapkan `ratio`. Misalnya, video 1280 × 720 menghasilkan 720 × 1280 pada rasio `9:16`. Sisi pendek ganjil dibulatkan ke bawah ke bilangan genap untuk H.264.

Batas unduhan YouTube `source_height` tetap 1080p secara default. Ekspor di atas resolusi masukan memperbesar gambar tanpa menambah detail asli. Untuk mengambil sumber hingga 4K dan mengikuti resolusi yang tersedia, gunakan `"source_height": 2160` dan `"render_height": "source"`. Opsi ekspor baru belum diuji di Starwish.

Mode bitrate `auto` mengikuti [kode encoder Studio](../clipping/studio/ffmpeg_utils.py). Batasnya mengikuti sisi pendek hasil, mulai dari 4 Mbps di bawah 1080p, 8 Mbps mulai 1080p, 12 Mbps mulai 1440p dan 20 Mbps mulai 2160p. Batas berlaku pada aliran video. Ukuran MP4 tetap bergantung pada adegan dan audio. `metadata.json` mencatat preset yang dipakai, pilihan bitrate, dan batas efektif `video_maxrate` per klip.

Contoh untuk merender ulang dengan detail lebih tinggi dari hasil analisis tersimpan.

```json
{
  "params": {
    "reuse": true,
    "video_crf": 18,
    "video_preset": "veryfast",
    "video_bitrate": "auto",
    "video_scale_algo": "lanczos"
  }
}
```

Saat `reuse` aktif, agen mewarisi pengaturan yang tidak dikirim. Jika resolusi berubah, agen menghitung ulang batas bitrate otomatis. Untuk mengubah kompresi saja, cukup kirim `{"params": {"reuse": true, "video_crf": 26}}`. Opsi setara pada `render.py` adalah `--video-crf`, `--video-preset`, `--video-bitrate`, dan `--video-scale-algo`.

### Watermark teks atau logo PNG

Watermark bersifat opsional. Pilih salah satu dari `watermark.text` dan `watermark.image` untuk semua klip dalam satu job. Watermark tampil pada video, termasuk hook dan B-roll. Thumbnail dan SRT dibuat terpisah. Posisi bawaan adalah kanan atas (`top-right`). Sembilan pilihan posisi tercantum di manifest. `opacity` menerima bilangan bulat 1–100 dengan nilai bawaan 70.

Untuk logo, lampirkan satu PNG statis dan isi `image` dengan nama file persis tanpa direktori. Contoh berikut memakai [logo OpenSource Clipping](../assets/images/opensource-clipping-logo-8x.png) saat merender ulang hasil sebelumnya.

```json
{
  "params": {
    "reuse": true,
    "watermark": {
      "image": "opensource-clipping-logo-8x.png",
      "position": "top-right",
      "padding": 48,
      "opacity": 90,
      "scale": 3
    }
  }
}
```

`padding` mengatur jarak logo atau teks dari tepi video akhir dalam piksel. Contoh di atas memberi jarak 48 piksel dari atas dan kanan. Gunakan bilangan bulat mulai dari 0 dan kurang dari setengah sisi pendek video. Nilai 0 menghilangkan jarak. Jika dikosongkan, agen menghitung 2% dari sisi pendek (22 piksel pada 1080 × 1920). Saat `reuse` mengubah resolusi, jarak otomatis ikut berubah dan jarak eksplisit tetap dalam piksel.

`scale` khusus gambar dan menentukan persentase tinggi video (1–100, bawaan 15). Agen menjaga rasio logo dan mengecilkannya bila perlu agar muat. Opasitas mengalikan nilai alfa tiap piksel sehingga latar transparan tetap transparan. Saat memakai `reuse`, lampirkan kembali PNG yang tersimpan di metadata atau tentukan dan lampirkan logo pengganti.

Untuk teks, sertakan `"watermark": {"text": "OpenSource Clipping", "position": "top-right", "padding": 48, "font_size": 36, "opacity": 40}` di parameter job. Contoh ini menghasilkan teks putih yang 60% transparan. Garis tepi mengikuti opasitas teks. Gunakan satu baris hingga 80 karakter. `font_size` khusus teks dan memakai piksel. Nilai 0 atau ukuran yang dikosongkan memakai sekitar 3% tinggi video. Teks panjang dapat diperkecil agar muat.

Untuk render lokal dengan `render.py`, tambahkan `--watermark-image assets/images/opensource-clipping-logo-8x.png --watermark-position top-right --watermark-padding 48 --watermark-opacity 90 --watermark-scale 3` atau `--watermark-text "OpenSource Clipping" --watermark-padding 48 --watermark-font-size 36 --watermark-opacity 40`. Opsi `--padding` juga diterima seperti di CLI Studio.

### Penajaman gambar dan cahaya tepi

Kedua efek mati secara bawaan. Aktifkan `video_sharpen` untuk menajamkan detail gambar sebelum watermark dan subtitle ditambahkan. Aktifkan `edge_glow` untuk memberi cahaya berwarna yang bergerak di empat sisi gambar sepanjang hook, klip utama, dan B-roll. Pengaturan ini berlaku untuk semua klip dalam satu permintaan.

Contoh render ulang memakai analisis yang sudah tersimpan.

```json
{
  "params": {
    "reuse": true,
    "video_sharpen": true,
    "edge_glow": true,
    "edge_glow_mode": "smooth"
  }
}
```

| `edge_glow_mode` | Cara kerja |
|---|---|
| `smooth` (bawaan) | Menyesuaikan kecepatan warna agar sambungan setiap 10 detik mulus. |
| `default` | Mempertahankan kecepatan asli Studio. Perubahan warna bisa terlihat saat efek berulang. |
| `full` | Membuat efek sepanjang video tanpa pengulangan. Klip panjang membutuhkan lebih banyak waktu CPU dan ruang sementara. |

Memilih mode saja tidak mengaktifkan efek. Kirim `"edge_glow": false` untuk mematikannya saat render ulang. Agen memakai [generator Studio](../clipping/studio/edge_glow.py) dan menggabungkan efek saat video dienkode. Audio dan waktu SRT tetap mengikuti hasil suntingan. Padanan di `render.py` adalah `--video-sharpen`, `--edge-glow`, dan `--edge-glow-mode`.

### Pelacakan wajah untuk podcast

Untuk gameplay, biarkan `face_tracking` mati (default). Untuk podcast, kirim `"ratio": "9:16", "face_tracking": true`. Agen memeriksa wajah empat kali per detik dengan BlazeFace di CPU. Jika hasil dari gambar lebar meragukan, agen memeriksa potongan gambar pada skala yang lebih dekat. Kamera memilih wajah dengan mempertimbangkan keyakinan detektor dan ukuran wajah. Saat dua wajah sama-sama meyakinkan dan ukurannya mirip, kamera cenderung mengikuti orang yang sedang berada dalam crop. Jika target hilang, kamera menahan posisi sebentar lalu kembali perlahan ke tengah. Klip tanpa target memakai crop tengah sepanjang video.

Tracking ini memakai satu crop 9:16 untuk rentang manual maupun hasil Qwen. Di Studio, tata letak dua panel (`--split-screen`) dan perpindahan berdasarkan suara (`--camera-switch`) merupakan mode tersendiri. Hook dan thumbnail agen memakai posisi dari waktu sumber yang sama. SRT dan audio tetap mengikuti waktu klip. Dalam metadata, `samples_with_face` menghitung sampel dengan target yang dipilih dan `framing` menunjukkan `face` atau `center` saat opsi aktif.

Untuk mengaktifkan **dynamic split** pada semua rentang atau highlight otomatis, kirim `{"ratio":"9:16","dynamic_split":true}`. Default-nya mati. Satu wajah memakai seluruh frame. Saat dua wajah atau lebih terdeteksi, agen mengambil dua wajah utama berdasarkan ukuran dari deteksi yang meyakinkan. Di antara keduanya, wajah kiri mengisi panel atas dan wajah kanan panel bawah. Jika wajah sesaat hilang, kedua panel ditahan sebentar. Pergantian adegan memicu pemeriksaan langsung. Mode ini bekerja di CPU tanpa token atau identifikasi suara. Jika kedua opsi aktif, `dynamic_split` menentukan layout, termasuk untuk hook dan thumbnail.

Aturan perpindahan layout berasal dari `clipping/studio/visual_layout.py`. Paket agen menyertakan salinannya untuk build mandiri. Tes memeriksa bahwa kedua berkas identik.

Saat crop bergerak, agen menghitung posisi di setiap frame 30 fps di antara dua sampel wajah dalam satu adegan. Saat kamera sumber berganti atau jumlah panel berubah, frame pertama langsung memakai posisi baru. Hook dan thumbnail menggunakan posisi pada waktu yang sama di sumber.

Parameter `track_deadzone` menentukan seberapa jauh wajah boleh bergerak sebelum crop ikut bergeser dalam mode `dynamic_split`. Nilainya 0–1, dengan default `0.08` (8% lebar crop penuh 9:16 pada kedua sumbu). Pada sumber 1920 × 1080, ini sekitar 49 piksel. Naikkan untuk kamera yang lebih tenang atau turunkan agar kamera merespons lebih cepat.

#### Fokus pembicara 4U dan 4V

Untuk podcast 9:16, aktifkan `speaker_focus` dengan `auto: true` atau berikan giliran bicara manual. Fitur ini mati secara default. Contoh berikut memilih kamera otomatis. Ubah `switch` menjadi `dim` untuk meredupkan pendengar.

```json
{
  "params": {
    "youtube_url": "https://www.youtube.com/watch?v=D5MnF6tq8ao",
    "ranges": [{"start": "03:12", "end": "03:52"}],
    "ratio": "9:16",
    "font_style": "HORMOZI",
    "subtitle_mode": "plain",
    "speaker_focus": {"mode": "switch", "auto": true}
  }
}
```

Agen membaca suara asli per klip pada 16 kHz mono sebelum menambahkan musik atau mengubah urutan adegan. [Sortformer 4spk v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) menghasilkan giliran bicara hingga empat label suara. Pada adegan dua panel, agen mengukur perubahan jarak antarbibir dengan MediaPipe pada 15 sampel per detik. Kamera hanya memilih sisi yang gerak bibirnya cukup jelas saat satu suara aktif setidaknya 0,4 detik.

Posisi diperiksa ulang setiap pergantian adegan. Saat dua suara bertumpuk, arah suara meragukan, atau audio tidak tersedia, agen mempertahankan tata letak visual. Label suara bersifat lokal per klip dan bisa tertukar atau tergabung. Wajah profil, mulut tertutup, tawa dan suara dari luar adegan bisa mengurangi akurasi. Periksa hasil sebelum menggunakan klip.

Untuk mengoreksi pilihan, kirim `turns` sebagai pengganti `auto`.

```json
{
  "params": {
    "ranges": [{"start": "03:12", "end": "03:52"}],
    "speaker_focus": {
      "mode": "switch",
      "turns": [
        {"speaker": "A", "start": 210.06, "end": 213.16, "side": "right"},
        {"speaker": "B", "start": 213.16, "end": 214.22, "side": "right"},
        {"speaker": "C", "start": 215.63, "end": 218.65, "side": "left"}
      ]
    }
  }
}
```

Gunakan 1–256 giliran dengan `speaker`, `start` dan `end` seperti [hasil diarization Studio](../clipping/diarization.py). Waktu dalam detik dihitung dari awal URL atau MP4 yang dikirim, sebelum hook dan pemotongan jeda. Tambahkan `side` untuk posisi pembicara **di gambar sumber**. Pisahkan giliran saat posisi berubah. Gunakan `unknown` untuk suara di luar gambar atau posisi yang meragukan.

- `switch` menampilkan pembicara tunggal memenuhi frame. `dim` mempertahankan dua panel dan melapisi panel pasif dengan warna hitam 45%. Teks subtitle tetap terang.
- Keduanya memakai deteksi wajah dynamic split secara otomatis. Wajah kiri berada di atas, wajah kanan di bawah. Saat ada satu wajah, tampilkan wajah tersebut penuh. Saat giliran kosong, tidak pasti atau tumpang tindih, pertahankan tampilan visual biasa.
- `metadata.json` menyimpan `speaker_turns_source` bernilai `auto` atau `provided`. Pada mode otomatis, `diarization.turns` mencatat giliran suara dan `speaker_focus.turns` mencatat hasil yang berhasil dicocokkan dengan wajah. Bila tidak ada kecocokan, lihat `diarization.reason`.
- Saat `reuse`, biarkan `speaker_focus` kosong dari permintaan untuk mengulang keputusan tersimpan. Kirim ulang objek dengan `auto: true` untuk menganalisis ulang suara, atau `{"speaker_focus":{"mode":"off"}}` untuk menonaktifkan fokus pembicara.

### Pratinjau lokal potongan jeda

Pada paket lengkap, `"silence_trim": true` mengaktifkan pemilihan segmen oleh Qwen untuk rentang manual maupun highlight otomatis. Default-nya `false`. FFmpeg mencari jeda internal minimal 0,50 detik di bawah −32 dB. Qwen membaca dialog di sekitar setiap jeda dan memilih bagian yang dipertahankan. Batas potong menyisakan sedikit suara ruangan di kedua sisi. Bila tidak ada kandidat, klip diputar utuh. Hook tetap utuh dan BGM mengikuti durasi akhir.

Di metadata, `keep_segments` memuat `start_time` dan `end_time` dalam detik dari awal video sumber. SRT memakai waktu klip hasil edit. Paket render manual ringan tidak menyertakan Qwen.

Untuk membandingkan satu sambungan, gunakan MP4 dan SRT dari render yang sama. Dari akar repositori, jalankan `python starwish/preview_pause.py clip.mp4 clip.srt preview --cut 25.400 25.900`. Perintah ini memakai FFmpeg dengan libx264 dan FFprobe lokal. Waktu dihitung dari awal klip dan dibulatkan ke frame 30 fps terdekat. Folder keluaran baru berisi `clip.mp4` dan `clip.srt`. Crop dan subtitle tertanam mengikuti frame yang dipertahankan. Audio dan waktu SRT ikut dipotong pada batas yang sama.

### Cuplikan pembuka

Untuk menambahkan cuplikan pembuka (*hook*), sertakan `"hook": {"start": "00:43.201", "end": "00:45.801"}` dalam parameter job. Waktu dihitung dari awal setiap klip terpilih. Rentang harus muat di setiap klip dan berdurasi minimal satu frame pada 30 fps. Tanpa parameter ini, video langsung memutar adegan utama.

Contoh tersebut menambahkan 2,6 detik dari klip yang sama. Empat frame terakhir pembuka menampilkan efek glitch, lalu klip diputar utuh dari awal. Audio asli, subtitle tertanam dan SRT mengikuti urutan ini. Durasi pembuka dibulatkan ke frame terdekat dan dicatat di `hook.duration_seconds` pada metadata. Musik, bila diaktifkan, berjalan terus melewati sambungan.

Untuk pembuka otomatis pada paket lengkap, gunakan `"hook_v2": true` dan hilangkan parameter `hook`. Qwen menilai kutipan bersama dan menyusun hingga tiga momen dengan gagasan berbeda. Setiap cuplikan berdurasi 3–6 detik. Sisakan minimal satu detik waktu sumber antarcuplikan. Kutipan yang hampir sama hanya dipakai sekali. Agen menggabungkan entri subtitle yang berdekatan dan dapat memecah entri panjang pada batas kata. Setelah setiap cuplikan, termasuk sebelum klip utama, muncul layar putih penuh selama empat frame pada 30 fps (sekitar 0,13 detik). Setiap kilatan disertai efek suara pendek bernada naik. Dialog dan subtitle berlanjut sesudahnya. Jika `silence_trim` juga aktif, pemangkasan jeda hanya berlaku untuk bagian utama.

Secara default `hook_v2` mati. Pada setiap klip, `metadata.json` mencatat urutan, teks dan rentang waktu relatif terhadap awal klip di `hook_v2.items`. Jika hanya satu atau dua momen memenuhi syarat, hanya momen itu yang diputar. Jika tidak ada, video langsung masuk ke bagian utama. Kekurangan jumlah momen dicatat di `hook_v2.reason`. SRT memakai waktu pemutaran MP4 termasuk pembuka.

### Narasi pembuka dengan AI

Opsi `voiceover` mati secara default. Pada paket lengkap, Qwen menulis pembuka pendek per klip dari dialog yang tersisa setelah pemangkasan jeda. Agen menyintesis suara secara lokal dengan [Supertonic 3](https://huggingface.co/Supertone/supertonic-3). Transkrip dan naskah tetap di workspace.

```json
{
  "params": {
    "ranges": [{"start": "03:12", "end": "03:52"}],
    "ratio": "9:16",
    "font_style": "HORMOZI",
    "subtitle_mode": "plain",
    "speaker_focus": {"mode": "dim", "auto": true},
    "voiceover": {"mode": "auto", "language": "id", "voice": "F1", "style": "reaction"}
  }
}
```

Jika hook aktif, hook diputar lebih dulu. Narasi memakai gambar diam dari awal klip, gelombang suara dan cahaya tepi. Dialog asli diputar utuh sesudahnya. BGM mengikuti pengaturan klip. Waktu setiap frasa narasi diukur dari audio sintesis. Subtitle narasi tampil per frasa, sedangkan dialog tetap mengikuti mode subtitle pilihan. Mode `off` pada subtitle tetap menghasilkan SRT.

- Pilih bahasa Indonesia (`id`, default) atau Inggris (`en`). Preset suara tersedia dalam pilihan `F1` (default), `F3`, `M1` dan `M3`.
- Gaya naskah Qwen dapat dipilih dari `summary` (default), `reaction`, `analysis` dan `lesson`. Periksa isi dan pelafalan singkatan sebelum menggunakan hasilnya.
- Untuk membaca teks sendiri, kirim `"voiceover":{"mode":"manual","script":"Apa bedanya dua istilah ini? Mari kita simak percakapannya."}`. Gunakan teks biasa sepanjang 1–280 karakter. Mode manual juga tersedia di paket tanpa Qwen.
- Di `metadata.json`, `voiceover.script` memuat teks final. `voiceover_intro` mencatat asal naskah, durasi, posisi dan jumlah cue. Dengan `reuse`, naskah tersimpan dibacakan ulang tanpa meminta naskah baru ke Qwen. Kirim pengaturan baru untuk menggantinya atau `"voiceover":{"mode":"off"}` untuk menghapus pembuka. Posisi B-roll dan waktu SRT mengikuti durasi baru.

### Musik latar

Musik tetap **mati** pada job baru (`"bgm_mode": "off"`), termasuk saat Anda hanya memilih kategori, trek atau volume. Aktifkan `background` untuk musik dengan volume tetap atau `ducking` untuk meredam musik ketika suara pembicara menguat.

#### Menjaga volume dialog

Saat musik aktif, `bgm_normalize` secara bawaan menjaga tingkat suara asli setiap klip. FFmpeg mengukur loudness terintegrasi (LUFS) sesudah hook dan pemangkasan jeda, lalu mengukur audio yang sama melalui mixer Studio dengan musik dibisukan. Selisih kedua pengukuran menentukan koreksi hingga ±6 dB. Agen menerapkannya setelah pencampuran agar perbandingan musik dan dialog tetap sama, lalu membatasi puncak audio sebelum enkode AAC.

Acuannya adalah seluruh audio klip sebelum BGM, termasuk suara lain yang sudah ada di rekaman. Karena itu, loudness akhir dengan musik dapat berbeda dari acuan. Normalisasi dilewati jika musik mati, volumenya 0%, atau audio asli tidak tersedia, hening, atau terlalu singkat untuk diukur (kurang dari 0,4 detik).

Contoh untuk merender ulang dengan trek yang tersimpan dan mengaktifkan normalisasi pada volume musik 20%.

```json
{"params": {"reuse": true, "bgm_mode": "ducking", "bgm_volume_percent": 20, "bgm_normalize": true}}
```

Untuk mempertahankan level mixer versi 0.31.0, gunakan `"bgm_normalize": false` atau `--no-bgm-normalize` di CLI. Mode `reuse` mengikuti nilai yang disimpan. Jika metadata lama belum memiliki pengaturan ini, normalisasi aktif secara bawaan saat mencampur musik.

Di `metadata.json`, bagian `bgm_loudness` tiap klip mencatat level awal (`source_lufs`), level setelah melewati mixer dengan musik dibisukan (`dialogue_before_gain_lufs`), koreksi (`gain_db`), dan level hasil akhir termasuk musik (`output_lufs`). Jika audio acuan tidak dapat diukur saat BGM aktif, `skipped` mencatat alasannya.

#### Pilih musik berdasarkan suasana tiap klip

Untuk job baru di paket lengkap, gunakan `"bgm_mood": "auto"`. Contoh ini memproses satu rentang dari MP4 terlampir. Opsi yang sama dapat dipakai untuk 1–3 highlight otomatis dari URL.

```json
{
  "params": {
    "ranges": [{"start": "03:12", "end": "03:52"}],
    "bgm_mode": "ducking",
    "bgm_mood": "auto",
    "bgm_volume_percent": 20
  }
}
```

Qwen menentukan kategori dari dialog utama sesudah pemangkasan jeda. Pengulangan dialog di hook tidak ikut dihitung. Untuk dialog di atas 4.000 karakter, agen memakai 2.000 karakter awal dan akhir. Seluruh klip berbagi satu proses Qwen untuk langkah ini. Jika dialog kosong atau model gagal memilih, agen memakai kategori `chill` dan mencatat alasannya di `bgm_mood_warning`. Mode `off` dan volume 0 melewati pemilihan musik.

Untuk memilih kategori sendiri, isi `bgm_mood` dengan `chill`, `epic`, `sad`, `suspense`, atau `upbeat`. Ini juga tersedia di paket manual dan CLI lokal, misalnya `--bgm-mode ducking --bgm-mood sad --bgm-volume-percent 20`. Studio mengambil satu trek secara acak dari kategori setiap klip. Beberapa klip bisa memperoleh lagu yang sama.

Gunakan salah satu dari `bgm_mood` atau `bgm_track`. Bila memilih berdasarkan kategori, `metadata.json` menyimpan `bgm_mood`, `bgm_mood_source` (`qwen`, `manual`, atau `fallback`) dan nama file `bgm_track` yang terpilih. Saat memakai `reuse`, hilangkan `bgm_mood`. Agen memakai kembali trek yang tersimpan tanpa menjalankan Qwen atau mengundi ulang. Untuk mengganti lagu, kirim `bgm_track`.

#### Pilih trek tertentu

Contoh berikut merender ulang podcast dengan *Peaceful Café Jazz* pada volume dasar 20%. Lampirkan kembali sumber, metadata, transkrip, serta B-roll dan logo bila dipakai.

```json
{
  "params": {
    "reuse": true,
    "bgm_mode": "ducking",
    "bgm_track": "alex-morgan-peaceful-cafe-jazz-relaxing-coffee-shop-541031.mp3",
    "bgm_volume_percent": 20
  }
}
```

Gunakan nama file persis dari tabel. Jika hanya mengaktifkan mode pada job baru, agen memakai `alex-morgan-background-music-545525.mp3` di 25% seperti sebelumnya. `bgm_volume_percent` menerima bilangan bulat 0–100. Nilai 0 melewati pencampuran agar audio klip tetap utuh. Saat `reuse`, Anda bisa mengganti volume saja dan mempertahankan trek serta mode sebelumnya. Bila musik aktif, metadata tiap klip menyimpan nama trek, persentase, dan nilai desimal `bgm_volume` untuk kompatibilitas.

| Kategori Studio | Pilihan `bgm_track` |
| --- | --- |
| [chill](../assets/bgm/chill/) | `alex-morgan-background-music-545525.mp3`<br>`alex-morgan-peaceful-cafe-jazz-relaxing-coffee-shop-541031.mp3` |
| [epic](../assets/bgm/epic/) | `alex-morgan-rock-rock-music-545492.mp3`<br>`jonasblakewood-adventure-trailer-528060.mp3`<br>`trailer-score-room-epic-cinematic-thriller-538890.mp3` |
| [sad](../assets/bgm/sad/) | `soulprodmusic-room-beautiful-melancholy-calm-piano-improvisation-126608.mp3`<br>`tomomi_kato-silhouette-2026ver-486531.mp3`<br>`vifotofreesounds-1800s-ambient-mood-486673.mp3` |
| [suspense](../assets/bgm/suspense/) | `the_mountain-cinematic-mood-129193.mp3`<br>`the_mountain-epic-mood-129192.mp3`<br>`virtualvisualviews-dueling-music-box-horror-373912.mp3` |
| [upbeat](../assets/bgm/upbeat/) | `alex-morgan-gentle-baby-sleep-lullaby-dream-548647.mp3`<br>`alex-morgan-hanuman-devotional-song-548645.mp3`<br>`alex-morgan-nature-ambient-548640.mp3`<br>`tolsetmusic-talking-about-love-romantic-piano-background-music-542958.mp3` |

Jika Anda menetapkan `bgm_track`, semua klip memakai trek itu. Musik dimulai dari awal lagu, diulang bila perlu, dan mengikuti durasi akhir setelah pemangkasan jeda serta penambahan hook. Jika klip tidak memiliki audio, kedua mode hanya memutar musik. Instalasi workspace memeriksa SHA-256 dari [15 trek Studio](opensource-clipping/bgm_tracks.sha256) dengan total 78,2 MB. Anda tidak perlu melampirkan MP3.

Untuk `render.py` lokal, tambahkan `--bgm-mode ducking --bgm-track alex-morgan-peaceful-cafe-jazz-relaxing-coffee-shop-541031.mp3 --bgm-volume-percent 20`.

### Preset subtitle dan thumbnail berjudul

`subtitle_mode` mengatur tampilan subtitle di semua MP4 dalam satu job, termasuk bagian hook. Pilih `karaoke` (default) untuk menyorot kata yang sedang diucapkan, `plain` untuk teks statis dengan preset font yang sama, atau `off` untuk video tanpa subtitle tertanam. Bila sumber hanya menyediakan waktu per kalimat, karaoke menampilkan teks statis. Ketiga mode menghasilkan SRT dengan teks dan waktu yang sama bila klip berisi caption.

`font_style` berlaku untuk seluruh job dan bisa diganti per rentang. Jika dihilangkan, render baru memakai `CLASSIC` dan mode `reuse` mempertahankan preset tersimpan. Untuk menggunakan gaya Studio bernama `DEFAULT`, kirim `"font_style": "DEFAULT"` secara eksplisit.

| Preset | Subtitle | Judul thumbnail |
|---|---|---|
| `CLASSIC` | DejaVu Sans Bold | DejaVu Sans |
| `DEFAULT` | Montserrat Black | Montserrat Medium |
| `STORYTELLER` | Inter | Lora Bold |
| `HORMOZI` | Montserrat | Anton |
| `CINEMATIC` | Roboto | Bebas Neue |

Keempat preset Studio mengikuti ukuran dan margin dari [konfigurasi Studio](../clipping/config.py). Pada video vertikal 720 × 1280, ukuran font ASS adalah 60 dan margin bawah 300. Mode karaoke menyorot kata aktif dengan warna kuning sesuai waktu kata dari sumber. Mengganti preset tidak mengubah teks maupun waktu SRT.

#### Animasi kata dari Studio

Aktifkan `advanced_text` untuk klip utama dan `advanced_text_hook` untuk hook tunggal atau Hook V2. Keduanya mati secara bawaan. Opsi khusus hook hanya berlaku bila klip memang memiliki hook.

- Dalam mode `plain`, kata muncul saat diucapkan. Kata pilihan bisa membesar lalu kembali ke ukuran target (`bounce_pop`) atau naik dari bawah (`stagger_up`).
- Dalam mode `karaoke`, baris tetap terlihat. Kata pilihan memakai ukuran dan font yang dipilih, sedangkan warna kuning mengikuti kata yang sedang diucapkan.
- Tanpa waktu per kata, baris tetap statis. Mode `off` melewati pemilihan kata dan penempelan subtitle. SRT tidak berisi efek visual.

Pada render baru dengan paket lengkap, Qwen memilih hingga enam kata dari dialog tiap klip. Agen menyimpan `typography_plan` dan asalnya di `metadata.json`. Paket manual dan render ulang tanpa rencana tersimpan memakai aturan lokal yang memprioritaskan singkatan, angka, dan kata panjang. Aturan ini juga dipakai bila proses Qwen tidak memberikan pilihan.

Contoh berikut mengubah hanya tampilan subtitle hook pada render ulang dengan hook yang sudah tersimpan.

```json
{
  "reuse": true,
  "subtitle_mode": "plain",
  "advanced_text": false,
  "advanced_text_hook": true,
  "typography_plan": [
    {"kata_utama": "RSUD", "style": "khusus", "scale_level": 2, "animasi": "bounce_pop"},
    {"kata_utama": "UGD", "style": "utama", "scale_level": 1, "animasi": "stagger_up"}
  ]
}
```

Bila diisi, `typography_plan` berlaku untuk semua klip. Gunakan maksimal enam kata berbeda tanpa spasi, masing-masing hingga 64 karakter. Huruf besar dan kecil dianggap sama. Pilih `utama` untuk font subtitle atau `khusus` untuk font aksen sesuai preset (Anton untuk `CLASSIC`). Ukuran 1–3 mengikuti skala Studio dan mengecil bila satu kata terlalu lebar. Kirim `[]` untuk menampilkan kata sesuai waktu tanpa aksen khusus.

#### Judul thumbnail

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
3. Manifest meminta NVIDIA T4 dengan VRAM 16 GB. Mesin kerja membaca MP4 dari `/job/input/` atau membaca video penuh hasil unduhan tool privat dari `/job/tool-output/`. Whisper dan Qwen memakai GPU secara bergantian. FFmpeg memakai CPU secara default, dengan opsi NVENC untuk encoding. Agen memeriksa durasi, format serta kemampuan dekode hasil. [Program mesin kerja](opensource-clipping/workspace_job.py) · [Spesifikasi GPU](https://starwish.ing/docs/gpu)
4. Starwish memeriksa hasil di `/job/output/` untuk menentukan penyelesaian job. Setelah agen terbit, pelanggan dapat memesannya dengan harga dalam *stars* dan batas waktu yang tercantum pada listing. [Kontrak hasil](https://starwish.ing/docs/job-contract.md)

## Dependensi, akses, dan isi paket

Untuk narasi, kedua build mengambil bobot asli ONNX Supertonic 3, empat preset suara, dan lisensi model dari revisi yang dipatok. Tambahan aset sekitar 400 MB. Build memverifikasi [SHA-256 berkas suara](opensource-clipping/voiceover.sha256). Model menggunakan ONNX Runtime CPU yang sudah menjadi dependensi workspace. Lihat [lisensi model](https://huggingface.co/Supertone/supertonic-3/blob/3cadd1ee6394adea1bd021217a0e650ede09a323/LICENSE) sebelum distribusi.

Build menambahkan sekitar 496 MB untuk [bobot ONNX Sortformer](https://huggingface.co/ardaminsin/diar_streaming_sortformer_4spk-v2.1-onnx) dan Face Landmarker. Berkas model beserta pemberitahuan dan lisensi NVIDIA diperiksa dengan SHA-256. Model memakai ONNX Runtime CPU dan MediaPipe di workspace. Audio dan gambar diproses secara lokal tanpa token model. Lisensi model terpisah dari lisensi proyek.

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
