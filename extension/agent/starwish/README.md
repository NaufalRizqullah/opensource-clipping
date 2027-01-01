# Render klip di Starwish

[Kontrak adapter Python v1 dan verifikasi offline](ADAPTER.md)

**Pengguna** · [Mulai dari satu MP4 atau tautan publik](USAGE.md) · [Contoh parameter siap pakai](examples/)

**Pengelola** · [Draf marketplace dalam dua bahasa](MARKETPLACE.md) · [Dependensi dan isi paket](#dependensi-akses-dan-isi-paket)

Agen `opensource-clipping` versi `0.57.3` menerima satu lampiran MP4 atau tautan video publik dari YouTube, Google Drive, TikTok, atau Instagram. Paket lengkap memilih 1–30 highlight otomatis dari seluruh transkrip. Anda juga bisa menentukan 1–3 rentang waktu sendiri. Secara default, setiap klip mengambil bagian tengah gambar sesuai rasio yang dipilih (default vertikal 1080 × 1920), memakai suara sumber jika tersedia, dan menampilkan subtitle saat ada teks pada rentang tersebut. [Manifest agen](opensource-clipping/agent.yaml) · [Roadmap 4S–4Y](ROADMAP.md#rincian-tahap-4s-sampai-4y)

Untuk menyisipkan B-roll, lampirkan MP4 pendamping dan sertakan `"broll": {"file": "monitor-igd.mp4", "duration": 4}` di parameter job. Nama file harus cocok dengan lampiran. Agen memakai 3, 4 (default), atau 5 detik pertama dan menempatkannya di tengah bagian utama setiap klip setelah pemangkasan jeda. Hook diputar lebih dulu. Suara dan subtitle podcast berlanjut selama sisipan. Waktu sisipan di MP4 akhir tercatat di `metadata.json` pada `broll.start_seconds` dan `broll.end_seconds`. B-roll mati jika parameter dihilangkan.

Untuk memilih posisi berdasarkan dialog, tambahkan `"placement": "qwen"` dan `"description": "Ilustrasi monitor pasien di IGD"` pada objek `broll`. Paket lengkap memilih dari jendela dialog pada bagian utama yang sudah dipangkas. Jika dipakai, metadata mencatat dialog terpilih dan waktu sisipan pada MP4 akhir, termasuk durasi hook, kilatan, dan narasi pembuka. Jika tidak ada dialog yang cocok, metadata mencatat `applied: false` dan alasannya. Paket manual mendukung posisi tengah.

Mulai 0.48.0, Studio dan Starwish memakai [broll_core.py](../../../clipping/broll_core.py) untuk menghitung posisi B-roll pada 30 fps. Misalnya, bila bagian utama setelah pemotongan berdurasi 10 detik, sisipan tengah 4 detik menempati detik 3–7. Dengan Hook V2 sepanjang 9,4 detik dan narasi 2 detik, metadata mencatat 14,4–18,4 detik. Saat `reuse` tanpa narasi, sisipan kembali ke 12,4–16,4 detik dan tetap mengikuti dialog yang sama. Frame akhir adalah frame pertama setelah sisipan. B-roll yang dimulai bersama dialog pertama tetap menunggu narasi selesai.

### Pilihan provider AI

Tanpa `ai_provider`, paket lengkap menjalankan Qwen3-4B GGUF melalui llama.cpp di workspace. Pilihan eksplisit `"ai_provider": "qwen"` memberi hasil konfigurasi yang sama. Jalur ini tidak memerlukan kunci AI.

Pada paket yang sudah dikonfigurasi, satu pilihan model berlaku untuk seluruh job, termasuk highlight, judul dan alasan, draf sosial, Hook V2, pemangkasan jeda, pemilihan kata, musik, posisi B-roll dan naskah narasi. Nama lama `broll.placement: "qwen"` tetap berarti penempatan otomatis dengan model yang dipilih. Whisper, sintesis ucapan dan render video tetap di workspace. Saat memakai provider eksternal, bagian transkrip, instruksi, pilihan waktu dan deskripsi B-roll yang relevan dapat dikirim ke layanan tersebut. Gunakan Qwen bila teks harus tetap lokal.

| `ai_provider` | Pilihan model | Kredensial pada harness |
| --- | --- | --- |
| `qwen` | Qwen3-4B lokal, tetap | Tidak perlu |
| `gemini` | `gemini_model` | `GEMINI_API_KEY` |
| `nvidia` | `nvidia_model` | `NVIDIA_API_KEY` |
| `vllm` | `vllm_model` dari server HTTPS milik operator | `VLLM_API_KEY` |
| `litellm` | `litellm_model` dengan awalan `openai/`, `anthropic/`, `groq/`, `openrouter/` atau `deepseek/` | Sesuai awalan, masing-masing `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY` atau `DEEPSEEK_API_KEY` |

Contoh parameter job untuk tiga highlight dengan LiteLLM pada paket yang mendukungnya

```json
{
  "url": "https://www.youtube.com/watch?v=mewsIHj4xmw",
  "clips": 3,
  "ai_provider": "litellm",
  "litellm_model": "openai/gpt-4o-mini",
  "litellm_max_tokens": 2048
}
```

**Menyiapkan paket opsional.** Dari akar repo, pemilik agen dapat membuat direktori baru dengan Python dan PyYAML. Contoh berikut mengaktifkan dua model. Perintah ini hanya menyiapkan berkas lokal.

```bash
python extension/agent/starwish/build_providers.py ../osc-ai --gemini-model gemini-2.5-flash --litellm-model openai/gpt-4o-mini
```

Gunakan `--nvidia-model` untuk NIM. Untuk vLLM, berikan `--vllm-model` dan `--vllm-base-url https://serve.example.org/v1` dengan host sendiri. Ulangi opsi model untuk mengizinkan beberapa model. Jika job hanya memilih provider, agen memakai model pertama pada daftar provider itu. Periksa daftar di `provider_routes.json` dan deklarasi `harness.credentials` pada manifest hasil. Daftarkan kredensial yang diperlukan melalui [Starwish](https://starwish.ing/docs/secrets-and-tool-logins). Hindari memasukkan kunci ke parameter job, URL, berkas repo atau log. SDK LiteLLM hanya dipasang pada harness saat Starwish membangun paket yang mengaktifkannya.

**Batas penggunaan.** Model harus mendukung pesan chat dan keluaran JSON. `local_max_tokens` untuk vLLM dan `litellm_max_tokens` untuk LiteLLM membatasi keluaran per permintaan. Setiap tugas juga punya batas keluaran internal. Pemecahan transkrip memakai hitungan token llama.cpp pada Qwen dan perkiraan konservatif dari ukuran teks UTF-8 untuk model eksternal. Satu job dapat mengirim beberapa permintaan berbayar, maksimal 96. Provider dan model yang tidak diaktifkan ditolak sebelum unduhan. Jika inferensi gagal, agen tidak berpindah provider. Fitur opsional seperti draf dan musik tetap mengikuti aturan cadangan masing-masing.

Untuk `reuse`, hilangkan semua opsi provider agar keputusan dan asal model pada metadata tetap tersimpan. Paket manual ringan tidak menerima pilihan provider. Integrasi eksternal sudah diuji lokal dengan respons simulasi. Koneksi provider asli dan pertukaran data lintas VM di Starwish masih perlu uji dev.

### Draf YouTube dan TikTok

Paket lengkap membuat draf untuk setiap highlight yang dipilih otomatis oleh model. Kirim `"social_metadata": false` untuk melewatinya. Untuk rentang manual, aktifkan secara eksplisit seperti contoh berikut.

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

Model membaca dialog klip. [Modul metadata Studio](../../../clipping/metadata.py) merapikan teks dan tag, menambahkan 2–3 hashtag dan mencantumkan sumber YouTube bila ada. Judul thumbnail tetap mengikuti pilihan klip. Periksa isi, bahasa dan kecocokan dengan dialog sebelum digunakan. Jika klip tidak memiliki dialog atau draf gagal divalidasi, periksa `social_metadata_warnings` pada klip tersebut. Video tetap bisa diunduh. Agen tidak mengunggah konten ke platform mana pun.

Saat `reuse` aktif, hilangkan parameter `social_metadata`. Paket lengkap maupun manual mempertahankan draf dalam metadata lama tanpa memanggil model. Jika belum ada draf, gunakan paket lengkap dengan rentang manual dan `"social_metadata": true` untuk membuatnya.

### Render ulang dari analisis tersimpan

Untuk mengganti gaya subtitle tanpa menjalankan model AI atau Whisper lagi, lampirkan MP4 sumber asli, `metadata.json` dan `transcript.json` dari render yang sama. Jika ada B-roll yang dipakai, lampirkan juga MP4 tersebut dengan nama yang sama. Pastikan awal video dan waktunya sama dengan sumber sebelumnya. MP4 hasil render sudah memuat hook dan potongan sehingga tidak cocok sebagai sumber.

```json
{"params": {"reuse": true, "font_style": "CINEMATIC"}}
```

Mode ini tersedia di paket lengkap dan manual. Agen mempertahankan urutan klip, judul, waktu kata, hook, jeda yang dipangkas, dan posisi B-roll. Pengaturan yang tidak dikirim mengikuti setiap klip sebelumnya. Anda dapat mengganti `font_style`, `subtitle_mode`, `words_per_sub`, `advanced_text`, `advanced_text_hook`, `typography_plan`, `ratio`, `render_height`, `video_encoder`, `video_sharpen`, `edge_glow`, `edge_glow_mode`, `watermark`, `bgm_mode`, `bgm_track`, `bgm_volume_percent`, `bgm_normalize`, `face_tracking`, `dynamic_split`, dan `track_deadzone`. Pelacakan wajah dihitung ulang saat aktif. Saat beralih dari 9:16 ke rasio lain, matikan pelacakan dan split.

Saat `reuse` aktif, jangan kirim `url`, `source`, `youtube_url`, `ranges`, `clips`, `hook_v2_items`, atau pengaturan analisis. Agen berhenti jika berkas wajib hilang atau jumlah entri subtitle berbeda tanpa perubahan `words_per_sub`. `analysis_reused: true` menandai hasil render ulang. `caption_source` dan nama model menunjukkan asal analisis lama. Jika `reuse` tidak dikirim, agen memproses sumber seperti biasa.

### Build untuk rentang manual

Untuk merender 1–3 rentang yang sudah diketahui, jalankan `python extension/agent/starwish/build_manual.py <direktori-baru>` dari akar repo (memerlukan PyYAML). Gunakan direktori hasil sebagai paket `starwish doctor` dan `starwish dev`. Profil T4 ini memasang FFmpeg, font Studio, dan Whisper medium dengan CTranslate2 serta pustaka CUDA. Paket tidak mengunduh Qwen, vLLM, atau PyTorch. Isi `params.ranges` kecuali saat `reuse` aktif. Tiap rentang dapat menyertakan `title` dan `font_style`. Untuk pemilihan otomatis, [siapkan paket utama](#modul-core-yang-dipakai-bersama) di `extension/agent/starwish/opensource-clipping`.

## Apa yang dikirim dan diterima pelanggan?

Pilih satu sumber yang Anda berhak proses. Waktu mulai dan akhir setiap klip dihitung dari awal video. Video harus mencakup semua rentang yang Anda minta.

| Sumber | Cara mengirim |
| --- | --- |
| MP4 | Lampirkan satu MP4. Untuk rekaman berisi percakapan, Qwen memilih satu highlight secara bawaan. Untuk video tanpa ucapan, tentukan `ranges`. |
| YouTube publik | Kirim `{"youtube_url": "https://www.youtube.com/watch?v=kR8bhkVAgBY"}` melalui kolom `params`. Akses bergantung pada YouTube. Jika YouTube meminta login dari IP pusat data, gunakan lampiran MP4. |
| Google Drive | Gunakan tautan satu file MP4 yang bisa diunduh tanpa login. Pilih `source` bernilai `gdrive`. |
| TikTok | Gunakan tautan video `/@nama/video/ID` atau tautan pendek `vm.tiktok.com`, `vt.tiktok.com` atau `www.tiktok.com/t/`. |
| Instagram | Gunakan satu Reel atau posting video `/reel/ID/`, `/reels/ID/`, `/p/ID/` atau `/tv/ID/`. |

### Google Drive, TikTok dan Instagram

Gunakan kolom `url` yang sama seperti di Studio. `source` opsional dan harus cocok dengan tautan. Agen mengenali platform dari alamat HTTPS. Contoh di bawah memakai ID ilustratif. Ganti URL dengan video yang Anda berhak proses.

```json
{"params": {"source": "gdrive", "url": "https://drive.google.com/file/d/FILE_ID/view", "clips": 2}}
```

```json
{"params": {"source": "tiktok", "url": "https://www.tiktok.com/@nama/video/1234567890123456789", "ranges": [{"start": 0, "end": 15}]}}
```

```json
{"params": {"source": "instagram", "url": "https://www.instagram.com/reel/SHORTCODE/"}}
```

- Google Drive juga menerima `/open?id=FILE_ID` dan `/uc?id=FILE_ID`. Bagikan file tunggal, bukan folder. Agen mengambil file asli.
- Untuk TikTok dan Instagram, [tool unduhan publik](opensource-clipping/public_download.py) mengutamakan MP4 H.264 sampai 1080p. Profil, album, siaran langsung, dan konten yang perlu login tidak didukung. Jika platform menolak unduhan, lampirkan MP4 asli.
- Tool ini berjalan tanpa cookie YouTube atau akun tambahan. Agen membuang parameter pelacakan, memeriksa trek video dengan ffprobe, lalu memindahkan MP4 dalam bagian hingga 32 MiB. Workspace mencocokkan ukuran dan SHA-256 sebelum menggunakan media.
- Whisper membaca audio. Gunakan `subtitle_source` bernilai `auto` atau `whisper`. Video tanpa ucapan atau dengan dialog kurang dari 20 detik memerlukan `ranges` manual. Paket lengkap juga dapat memilih 1–30 highlight secara otomatis.
- `source_platform` di `metadata.json` dan `transcript.json` mencatat platform. URL ketiga sumber baru tidak disertakan dalam draf sosial. Untuk `reuse`, lampirkan MP4 asli beserta berkas analisis dan hilangkan parameter URL.

### Sumber YouTube

Pilihan `"source": "youtube"` bersama `url` juga didukung. Jika memakai `youtube_url` lama, hilangkan `url` dan `source`. Parameter `source_height` dan `exact_source_height` khusus untuk YouTube.

Untuk YouTube, agen memilih resolusi sumber tertinggi dengan audio sampai 1080p secara default. Sebelum mengunduh, tool membandingkan ukuran sumber dan kebutuhan ruang sementara dengan sisa disk. Jika 720p melebihi kapasitas dan 480p muat, agen mengambil 480p. Log CPU mencatat ukuran dalam byte, dasar pengukuran, dan format yang dipilih. Untuk 2K gunakan `"source_height": 1440` dan untuk 4K gunakan `"source_height": 2160` bersama `youtube_url`. Batas dihitung pada sisi pendek gambar. Parameter `ratio` berlaku untuk semua MP4 dan thumbnail dalam satu job. Pada resolusi ekspor default 1080p, ukurannya adalah `9:16` (1080 × 1920, default), `16:9` (1920 × 1080), `1:1` (1080 × 1080), `4:5` (1080 × 1350), atau `3:4` (1080 × 1440). Gunakan `render_height` untuk memilih [resolusi ekspor](#kualitas-ekspor) secara terpisah dari resolusi unduhan YouTube. Waktu subtitle SRT tetap relatif terhadap awal klip. Audio boleh tersedia terpisah. Pada resolusi sama, agen mengutamakan MP4. Sumber dalam kontainer lain dikonversi menjadi MP4 untuk render. Log tool mencatat resolusi, kontainer, dan codec yang ditawarkan dan dipilih, status runtime JavaScript, versi yt-dlp dan EJS, serta kategori warning yang disaring.

### Cookie untuk sumber YouTube

Tool privat menggunakan yt-dlp 2026.11.23 dan Deno 2.9.8 yang diverifikasi dengan SHA-256 seperti di Kaggle. Log mencatat apakah yt-dlp memiliki header cookie untuk URL video. Isi cookie tetap berada di tool privat.

Tool memverifikasi sertifikat TLS dan nama host saat mengambil video dan subtitle. Versi `0.5.2` memakai CA sistem dan bundle CA yang diberikan oleh lingkungan tool Starwish. Jika verifikasi gagal, log menampilkan kode verifikasi OpenSSL bila tersedia.

Jika FFmpeg gagal saat menyiapkan sumber, lihat hasil tool `youtube-source` di log job. Mulai versi `0.5.3`, log menampilkan kode keluar proses bila tersedia, pesan standar FFmpeg yang dikenali, ukuran berkas media sementara, dan sisa ruang disk saat gagal. Penyaring membuang teks bebas yang dapat memuat cookie atau URL bertanda tangan.

Pemilik agen menyediakan satu kredensial file Starwish bernama `OSC_YOUTUBE_COOKIES` berupa ekspor Netscape. Tool privat `youtube-source` memakai sesi itu untuk mengunduh video publik dan mengambil subtitle. Tool memfilter cookie berdasarkan domain YouTube dan masa berlaku. T4 menerima MP4 serta teks dan waktu subtitle. Permintaan pengguna cukup memuat URL. Cookie berlaku pada akun pembuat agen dan dapat digunakan oleh job yang memakai tool tersebut. Starwish memeriksa ketersediaan kredensial saat menyiapkan agen, termasuk bila pengujian tertentu memakai lampiran MP4.

Simpan ekspor di luar folder agen. Daftarkan melalui `starwish credentials file OSC_YOUTUBE_COOKIES /path/to/youtube_cookies.txt --agent ./extension/agent/starwish/opensource-clipping --yes`. Jika CLI masih melihat manifest versi lama, jalankan `dev` untuk mendaftarkan manifest terbaru, lalu daftarkan kredensial setelah CLI meminta file. Untuk satu percobaan, hapus salinan vault sesudah job selesai dengan `starwish credentials remove OSC_YOUTUBE_COOKIES`. YouTube tetap dapat menolak sesi yang kedaluwarsa atau akses dari pusat data. [Kredensial file Starwish](https://starwish.ing/docs/secrets-and-tool-logins.md)

### Memilih 1–30 highlight secara otomatis

`clips` adalah target. Misalnya, `{"clips": 30}` meminta paling banyak 30 klip tanpa tumpang tindih. Untuk 30 klip, setidaknya perlu 10 menit materi yang cocok karena setiap klip minimal 20 detik. Durasi sumber saja tidak menjamin semua klip tersedia. Rentang manual tetap 1–3.

| Peringkat | Lokasi hasil |
| --- | --- |
| 1–3 | MP4, JPEG dan SRT jika ada, masing-masing sebagai berkas terpisah |
| 4–30 | Satu `clips_extra.zip` berisi berkas dengan akhiran peringkat, misalnya `clip_4.mp4`, `thumbnail_4.jpg` dan `clip_4.srt` |

Jika ada ZIP, `metadata.json` memuat `clips_archive`. Entri klip di dalam ZIP juga mencantumkan `archive`. Ekstrak ZIP ke folder yang sama dengan berkas lainnya untuk menyatukan hasil. Untuk `reuse`, gunakan MP4 sumber dan kedua JSON seperti biasa. Agen membuat ulang ZIP jika perlu.

**Kapasitas job.** [Batas Starwish](https://starwish.ing/docs/limits) mencakup 10 GiB per berkas, 20 berkas tambahan dan 10 menit per job GPU untuk dev, test atau publish. Sejak 0.57.1, batas internal 600 detik berlaku untuk semua job, termasuk pengambilan video, render manual dan `reuse`, baik di CPU maupun GPU. Agen menyisihkan 35 detik ditambah perkiraan waktu penyalinan hasil. Biaya analisis, waktu render terlama dan ukuran berkas yang telah selesai memengaruhi jumlah klip berikutnya. Agen juga menyisakan 128 MiB ruang disk dan menghitung batas panggilan provider eksternal.

Jika waktu atau ruang tersisa diperkirakan kurang, agen mengirim peringkat yang sudah selesai dan mencatat alasannya di `shortfall_reason`. Bila belum ada satu pun klip lengkap, job gagal. Batas waktu platform tetap berlaku dan dapat menghentikan job sebelum agen selesai. Uji pada sumber yang sama dengan pengaturan yang akan dipakai sebelum menjanjikan hasil 30 klip.

Di paket lengkap, lampirkan satu MP4 dan kosongkan `params` untuk meminta satu highlight. Untuk meminta tiga highlight, cukup isi `params` seperti berikut.

```json
{"clips": 3}
```

Whisper mentranskripsikan seluruh audio MP4. Agen melewati tool YouTube dan tidak mencantumkan URL sumber dalam draf. Jika ada MP4 kedua untuk B-roll, sebutkan namanya di `broll.file`.

Untuk sumber daring, masukkan URL di `params` tanpa melampirkan MP4 sumber. Semua jenis sumber menerima `clips` berupa bilangan bulat 1–30 dengan bawaan 1. Jika menentukan `ranges`, hilangkan `clips`.

```json
{"youtube_url": "https://www.youtube.com/watch?v=mewsIHj4xmw", "clips": 3}
```

Untuk YouTube, agen mengunduh video penuh satu kali. Secara default agen memakai caption YouTube bila tersedia dan Whisper medium sebagai cadangan. [Sumber subtitle dan Whisper](#sumber-subtitle-dan-whisper) Pada konfigurasi standar, Qwen3-4B-GGUF Q4_K_M melalui llama.cpp membaca seluruh transkrip di T4 Starwish dengan batas 16.384 token per permintaan. Transkrip panjang dibagi pada batas subtitle dengan sebagian teks yang sama di dua bagian berurutan. Untuk permintaan sampai tiga klip, model memilih kandidat secara berurutan. Untuk 4–30 klip, model menilai hingga 12 kandidat sekaligus dalam satu bagian. Durasi kandidat 20–60 detik. Agen memeringkat semua kandidat menurut skor, menyaring rentang yang bertumpuk, lalu meminta judul dan alasan untuk setiap pilihan. Jika tidak ada ucapan atau rentang transkrip kurang dari 20 detik, agen meminta rentang manual. [Kode seleksi](opensource-clipping/highlight.py)

Untuk meninjau hasil, putar `clip.mp4` dengan audio sumber dan buka `clip.srt` untuk melihat waktu subtitle relatif terhadap klip. Pasangan kedua dan ketiga memakai akhiran `_2` dan `_3`. `metadata.json` mencatat `requested_clips`, `returned_clips`, dan `shortfall_reason` jika hasil lebih sedikit dari permintaan. Setiap entri `clips` memuat `rank`, `start_seconds`, `end_seconds`, `title`, `reason`, `viral_score` dan `windows_evaluated`. Waktu mulai dan akhir mengacu pada video sumber. Skor adalah penilaian model. `transcript.json` memuat teks yang digunakan dengan `coverage: "full_source"`.

### Merender rentang pilihan sendiri

Contoh `params` berikut mengambil 45 detik di menit keenam dari video YouTube.

```json
{
  "youtube_url": "https://www.youtube.com/watch?v=kR8bhkVAgBY",
  "ranges": [{"start": "06:00", "end": "06:45"}]
}
```

Isi `ranges` dengan satu sampai tiga pasangan `start` dan `end`. Keduanya menerima angka dalam detik (misalnya `360` dan `405`) atau teks dalam format `MM:SS` dan `HH:MM:SS`, dengan pecahan detik opsional seperti `"06:00.5"`. Nilai awal minimal nol dan nilai akhir harus lebih besar. Untuk mengulang potongan awal MP4 bawaan versi lama, kirim `"ranges": [{"start": 0.2, "end": 59.6}]`.

Klip pertama mendapat nama `clip.mp4` dan `thumbnail.jpg`. Klip berikutnya memakai akhiran `_2` dan `_3` sesuai urutan permintaan. Setiap entri dalam `metadata.json` mencatat nama file, waktu sumber, dimensi, audio, `font_style`, dan `thumbnail_title`. [Manifest agen](opensource-clipping/agent.yaml)

### Kualitas ekspor

Sejak 0.53.0, Studio dan Starwish memakai [render_layout_core.py](../../../clipping/render_layout_core.py) untuk menghitung ukuran gambar, ukuran huruf, dan margin subtitle. Pilihan bawaan tetap `ratio: "9:16"` dan `render_height: 1080`. MP4 dan thumbnail memakai dimensi yang sama. Mengubah rasio tidak mengubah waktu atau isi SRT.

| Rasio | Sisi pendek 480 px | Sisi pendek 1080 px |
|---|---|---|
| `9:16` | 480 × 854 | 1080 × 1920 |
| `16:9` | 854 × 480 | 1920 × 1080 |
| `1:1` | 480 × 480 | 1080 × 1080 |
| `4:5` | 480 × 600 | 1080 × 1350 |
| `3:4` | 480 × 640 | 1080 × 1440 |

Untuk `render_height: "source"`, Starwish memakai sisi pendek video masukan. Studio memakai tinggi sumber sebagai acuan. Gunakan nilai piksel yang sama di kedua aplikasi bila ingin ukuran keluaran yang sama untuk video vertikal.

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

Mode bitrate `auto` mengikuti [kode encoder Studio](../../../clipping/studio/ffmpeg_utils.py). Batasnya mengikuti sisi pendek hasil, mulai dari 4 Mbps di bawah 1080p, 8 Mbps mulai 1080p, 12 Mbps mulai 1440p dan 20 Mbps mulai 2160p. Batas berlaku pada aliran video. Ukuran MP4 tetap bergantung pada adegan dan audio. `metadata.json` mencatat preset yang dipakai, pilihan bitrate, dan batas efektif `video_maxrate` per klip.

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

Sejak 0.52.0, Starwish dan Studio memakai [watermark_core.py](../../../clipping/watermark_core.py) untuk menentukan posisi teks dan logo, menghitung ukuran logo, serta menerapkan opasitas pada piksel transparan. Jika ingin menyamakan letak watermark di kedua aplikasi, isi `position` dan `padding` secara eksplisit. Studio memakai tengah kanan dan jarak 0 piksel secara bawaan. Starwish memakai kanan atas dan jarak 2% dari sisi pendek.

Untuk logo, lampirkan satu PNG statis dan isi `image` dengan nama file persis tanpa direktori. Contoh berikut memakai [logo OpenSource Clipping](../../../assets/images/opensource-clipping-logo-8x.png) saat merender ulang hasil sebelumnya.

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

Sejak 0.54.0, Studio dan Starwish memakai [video_effects_core.py](../../../clipping/video_effects_core.py) untuk filter penajaman dan durasi cahaya tepi. Durasi efek dibulatkan ke atas dalam satuan frame pada 30 fps agar cahaya mencapai frame terakhir. Hook tunggal tetap menggeser warna menjelang pergantian adegan. Hook V2 tetap memakai kilatan putih dan suara sesuai [timeline Hook V2](../../../clipping/hook_core.py).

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

Memilih mode saja tidak mengaktifkan efek. Kirim `"edge_glow": false` untuk mematikannya saat render ulang. Agen memakai [generator Studio](../../../clipping/studio/edge_glow.py) dan menggabungkan efek saat video dienkode. Audio dan waktu SRT tetap mengikuti hasil suntingan. Padanan di `render.py` adalah `--video-sharpen`, `--edge-glow`, dan `--edge-glow-mode`.

### Pelacakan wajah untuk podcast

Untuk gameplay, biarkan `face_tracking` mati (default). Untuk podcast, kirim `"ratio": "9:16", "face_tracking": true`. Agen memeriksa wajah empat kali per detik dengan BlazeFace di CPU. Jika hasil dari gambar lebar meragukan, agen memeriksa potongan gambar pada skala yang lebih dekat. Kamera memilih wajah dengan mempertimbangkan keyakinan detektor dan ukuran wajah. Saat dua wajah sama-sama meyakinkan dan ukurannya mirip, kamera cenderung mengikuti orang yang sedang berada dalam crop. Jika target hilang, kamera menahan posisi sebentar lalu kembali perlahan ke tengah. Klip tanpa target memakai crop tengah sepanjang video.

Tracking ini memakai satu crop 9:16 untuk rentang manual maupun hasil AI. Di Studio, tata letak dua panel (`--split-screen`) dan perpindahan berdasarkan suara (`--camera-switch`) merupakan mode tersendiri. Hook dan thumbnail agen memakai posisi dari waktu sumber yang sama. SRT dan audio tetap mengikuti waktu klip. Dalam metadata, `samples_with_face` menghitung sampel dengan target yang dipilih dan `framing` menunjukkan `face` atau `center` saat opsi aktif.

Untuk mengaktifkan **dynamic split** pada semua rentang atau highlight otomatis, kirim `{"ratio":"9:16","dynamic_split":true}`. Default-nya mati. Satu wajah memakai seluruh frame. Saat dua wajah atau lebih terdeteksi, agen mengambil dua wajah utama berdasarkan ukuran dari deteksi yang meyakinkan. Di antara keduanya, wajah kiri mengisi panel atas dan wajah kanan panel bawah. Jika wajah sesaat hilang, kedua panel ditahan sebentar. Pergantian adegan memicu pemeriksaan langsung. Mode ini bekerja di CPU tanpa token atau identifikasi suara. Jika kedua opsi aktif, `dynamic_split` menentukan layout, termasuk untuk hook dan thumbnail.

Studio dan Starwish memakai [visual_layout.py](../../../clipping/studio/visual_layout.py) untuk memilih tampilan penuh atau split berdasarkan jumlah wajah dan perubahan adegan. Modul ini juga memilih sampel untuk menghitung gerakan crop.

Sejak 0.51.0, [framing_core.py](../../../clipping/framing_core.py) menghitung gerakan crop untuk Studio dan Starwish. Selama wajah bergerak di dalam zona diam, kamera tetap di tempat. Jika wajah melewati batas, kamera mengikuti sebagian jarak di luar zona itu. Dalam mode `face_tracking` biasa, zona diam horizontal sebesar 15% lebar crop dan kamera mengikuti 30% dari jarak berlebih pada tiap sampel. Dalam mode `dynamic_split`, kamera mengikuti 45% dari jarak berlebih pada masing-masing sumbu. Studio tetap mengikuti pengaturan pelacakan dari CLI.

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

Gunakan 1–256 giliran dengan `speaker`, `start` dan `end` seperti [hasil diarization Studio](../../../clipping/diarization.py). Waktu dalam detik dihitung dari awal URL atau MP4 yang dikirim, sebelum hook dan pemotongan jeda. Tambahkan `side` untuk posisi pembicara **di gambar sumber**. Pisahkan giliran saat posisi berubah. Gunakan `unknown` untuk suara di luar gambar atau posisi yang meragukan.

Sejak 0.57.0, mode otomatis dan manual memakai [modul pembicara bersama](../../../clipping/speaker_core.py). Starwish menyelaraskan awal dan akhir giliran ke frame pertama pada atau setelah waktu tersebut di video 30 fps. Jika A selesai dan B mulai pada detik yang sama, frame itu mengikuti B. Jika dua giliran A bertumpuk pada sisi yang sama, kamera tetap mengikuti A selama salah satunya masih aktif.

- `switch` menampilkan pembicara tunggal memenuhi frame. `dim` mempertahankan dua panel dan melapisi panel pasif dengan warna hitam 45%. Teks subtitle tetap terang.
- Keduanya memakai deteksi wajah dynamic split secara otomatis. Wajah kiri berada di atas, wajah kanan di bawah. Saat ada satu wajah, tampilkan wajah tersebut penuh. Saat giliran kosong, tidak pasti atau tumpang tindih, pertahankan tampilan visual biasa.
- `metadata.json` menyimpan `speaker_turns_source` bernilai `auto` atau `provided`. Pada mode otomatis, `diarization.turns` mencatat giliran suara dan `speaker_focus.turns` mencatat hasil yang berhasil dicocokkan dengan wajah. Bila tidak ada kecocokan, lihat `diarization.reason`.
- Saat `reuse`, biarkan `speaker_focus` kosong dari permintaan untuk mengulang keputusan tersimpan. Kirim ulang objek dengan `auto: true` untuk menganalisis ulang suara, atau `{"speaker_focus":{"mode":"off"}}` untuk menonaktifkan fokus pembicara.

### Pratinjau lokal potongan jeda

Pada paket lengkap, `"silence_trim": true` mengaktifkan pemilihan segmen oleh AI untuk rentang manual maupun highlight otomatis. Default-nya `false`. FFmpeg mencari jeda internal minimal 0,50 detik di bawah −32 dB. Model membaca dialog di sekitar setiap jeda dan memilih bagian yang dipertahankan. Batas potong menyisakan sedikit suara ruangan di kedua sisi. Bila tidak ada kandidat, klip diputar utuh. Hook tetap utuh dan BGM mengikuti durasi akhir.

Di metadata, `keep_segments` memuat `start_time` dan `end_time` dalam detik dari awal video sumber. SRT memakai waktu klip hasil edit. Paket render manual ringan tidak menyertakan Qwen.

Mulai 0.47.0, Studio dan Starwish memakai [trim_core.py](../../../clipping/trim_core.py) untuk menghitung posisi potongan pada 30 fps. Setiap frame video dipasangkan dengan 1.600 sampel audio pada 48 kHz. Contohnya, bila dua jeda masing-masing 0,5 detik dihapus dari klip utama 5 detik, durasi bagian utama menjadi 4 detik. Durasi intro ditambahkan terpisah. Waktu SRT, sorotan kata, B-roll, dan pengambilan thumbnail mengikuti sambungan tersebut.

Saat `reuse` aktif, Starwish membaca `keep_segments` tanpa mengulang pemilihan AI. Rentang harus berurutan, tidak tumpang tindih dan mencakup awal serta akhir klip asli. Jeda yang hilang setelah pembulatan ke frame akan ditolak. Studio tetap bisa memakai pilihan AI yang memangkas tepi klip dalam mode multisegmen.

Untuk membandingkan satu sambungan, gunakan MP4 dan SRT dari render yang sama. Dari akar repositori, jalankan `python extension/agent/starwish/preview_pause.py clip.mp4 clip.srt preview --cut 25.400 25.900`. Perintah ini memakai FFmpeg dengan libx264 dan FFprobe lokal. Waktu dihitung dari awal klip dan dibulatkan ke frame 30 fps terdekat. Folder keluaran baru berisi `clip.mp4` dan `clip.srt`. Crop dan subtitle tertanam mengikuti frame yang dipertahankan. Audio dan waktu SRT ikut dipotong pada batas yang sama.

### Cuplikan pembuka

Untuk menambahkan cuplikan pembuka (*hook*), sertakan `"hook": {"start": "00:43.201", "end": "00:45.801"}` dalam parameter job. Waktu dihitung dari awal setiap klip terpilih. Rentang harus muat di setiap klip dan berdurasi minimal satu frame pada 30 fps. Tanpa parameter ini, video langsung memutar adegan utama.

Contoh tersebut menambahkan 2,6 detik dari klip yang sama. Empat frame terakhir pembuka menampilkan efek glitch, lalu klip diputar utuh dari awal. Audio asli, subtitle tertanam dan SRT mengikuti urutan ini. Durasi pembuka dibulatkan ke frame terdekat dan dicatat di `hook.duration_seconds` pada metadata. Musik, bila diaktifkan, berjalan terus melewati sambungan.

Untuk pembuka otomatis pada paket lengkap, gunakan `"hook_v2": true` dan hilangkan parameter `hook`. Atur `hook_v2_items` ke bilangan bulat 2–6 untuk membatasi jumlah cuplikan pembuka **per klip** (default 3). Model memilih momen dengan gagasan berbeda. Setiap cuplikan berdurasi 3–6 detik. Sisakan minimal satu detik waktu sumber antarcuplikan. Kutipan yang hampir sama hanya dipakai sekali. Agen menggabungkan entri subtitle yang berdekatan dan dapat memecah entri panjang pada batas kata. Setelah setiap cuplikan, termasuk sebelum klip utama, muncul layar putih penuh selama empat frame pada 30 fps (sekitar 0,13 detik). Setiap kilatan disertai efek suara pendek bernada naik. Dialog dan subtitle berlanjut sesudahnya. Jika `silence_trim` juga aktif, pemangkasan jeda hanya berlaku untuk bagian utama.

Hook V2 tetap mati sampai Anda mengaktifkannya. Jika momen yang layak kurang dari batas, model dapat memilih lebih sedikit, bahkan satu atau nol. Jika tidak ada, video langsung masuk ke bagian utama. Untuk tiap klip, `metadata.json` menyimpan batas dan jumlah aktual di `hook_v2.requested_items` dan `hook_v2.returned_items`, urutan dan waktu cuplikan di `hook_v2.items`, serta alasan kekurangan di `hook_v2.reason`. Waktu SRT mengikuti pemutaran MP4 termasuk pembuka.

Mulai 0.46.0, Studio dan Starwish memakai [hook_core.py](../../../clipping/hook_core.py) untuk memproses pilihan AI sesuai urutan pemutaran dan menghitung durasi dalam frame. Studio memakai waktu video sumber dan dapat membagi hook cadangan. Starwish memakai waktu relatif terhadap klip dan mempertahankan pilihan yang lolos pemeriksaan. Saat render ulang dengan `reuse`, urutan cuplikan tersimpan tetap dipakai. Audio, sorotan subtitle, SRT dan awal bagian utama mengikuti posisi transisi yang sama. Tiga cuplikan masing-masing 3 detik dengan tiga kilatan 4 frame menghasilkan intro 9,4 detik pada 30 fps.

Contoh berikut memakai MP4 terlampir dengan maksimal empat kata per subtitle dan lima cuplikan pembuka.

```json
{
  "params": {
    "ranges": [{"start": "03:12", "end": "03:52"}],
    "words_per_sub": 4,
    "hook_v2": true,
    "hook_v2_items": 5
  }
}
```

### Narasi pembuka dengan AI

Opsi `voiceover` mati secara default. Pada paket lengkap, model menulis pembuka pendek per klip dari dialog yang tersisa setelah pemangkasan jeda. Agen menyintesis suara secara lokal dengan [Supertonic 3](https://huggingface.co/Supertone/supertonic-3). Dengan Qwen lokal, transkrip dan naskah tetap di workspace. Jika Anda memilih provider eksternal untuk narasi otomatis, provider itu menerima teks dialog untuk menyusun naskah.

Sejak 0.49.0, Studio dan Starwish memakai [voiceover_core.py](../../../clipping/voiceover_core.py) untuk panduan gaya dan perhitungan durasi. Starwish mencatat waktu setiap frasa berdasarkan jumlah sampel audio sebelum membulatkan durasi seluruh pembuka ke frame berikutnya. Pada 30 fps, satu frame memuat 1.470 sampel WAV pada 44,1 kHz atau 1.600 sampel audio keluaran pada 48 kHz. Gambar pembuka, audio, dan waktu mulai dialog mengikuti jumlah frame yang sama.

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
- Gaya naskah AI dapat dipilih dari `summary` (default), `reaction`, `analysis` dan `lesson`. Periksa isi dan pelafalan singkatan sebelum menggunakan hasilnya.
- Untuk membaca teks sendiri, kirim `"voiceover":{"mode":"manual","script":"Apa bedanya dua istilah ini? Mari kita simak percakapannya."}`. Gunakan teks biasa sepanjang 1–280 karakter. Mode manual juga tersedia di paket tanpa Qwen.
- Di `metadata.json`, `voiceover.script` memuat teks final. `voiceover_intro` mencatat asal naskah, durasi, posisi dan jumlah cue. Dengan `reuse`, naskah tersimpan dibacakan ulang tanpa meminta naskah baru ke model. Kirim pengaturan baru untuk menggantinya atau `"voiceover":{"mode":"off"}` untuk menghapus pembuka. Posisi B-roll dan waktu SRT mengikuti durasi baru.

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

Untuk job baru di paket lengkap, gunakan `"bgm_mood": "auto"`. Contoh ini memproses satu rentang dari MP4 terlampir. Opsi yang sama dapat dipakai untuk 1–30 highlight otomatis dari MP4 maupun URL.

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

Model menentukan kategori dari dialog utama sesudah pemangkasan jeda. Pengulangan dialog di hook tidak ikut dihitung. Untuk dialog di atas 4.000 karakter, agen memakai 2.000 karakter awal dan akhir. Seluruh klip berbagi satu proses pemilihan untuk langkah ini. Jika dialog kosong atau model gagal memilih, agen memakai kategori `chill` dan mencatat alasannya di `bgm_mood_warning`. Mode `off` dan volume 0 melewati pemilihan musik.

Untuk memilih kategori sendiri, isi `bgm_mood` dengan `chill`, `epic`, `sad`, `suspense`, atau `upbeat`. Ini juga tersedia di paket manual dan CLI lokal, misalnya `--bgm-mode ducking --bgm-mood sad --bgm-volume-percent 20`. Studio mengambil satu trek secara acak dari kategori setiap klip. Beberapa klip bisa memperoleh lagu yang sama.

Gunakan salah satu dari `bgm_mood` atau `bgm_track`. Bila memilih berdasarkan kategori, `metadata.json` menyimpan `bgm_mood`, `bgm_mood_source` (`qwen`, `manual`, atau `fallback`) dan nama file `bgm_track` yang terpilih. Saat memakai `reuse`, hilangkan `bgm_mood`. Agen memakai kembali trek yang tersimpan tanpa menjalankan model atau mengundi ulang. Untuk mengganti lagu, kirim `bgm_track`.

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
| [chill](../../../assets/bgm/chill/) | `alex-morgan-background-music-545525.mp3`<br>`alex-morgan-peaceful-cafe-jazz-relaxing-coffee-shop-541031.mp3` |
| [epic](../../../assets/bgm/epic/) | `alex-morgan-rock-rock-music-545492.mp3`<br>`jonasblakewood-adventure-trailer-528060.mp3`<br>`trailer-score-room-epic-cinematic-thriller-538890.mp3` |
| [sad](../../../assets/bgm/sad/) | `soulprodmusic-room-beautiful-melancholy-calm-piano-improvisation-126608.mp3`<br>`tomomi_kato-silhouette-2026ver-486531.mp3`<br>`vifotofreesounds-1800s-ambient-mood-486673.mp3` |
| [suspense](../../../assets/bgm/suspense/) | `the_mountain-cinematic-mood-129193.mp3`<br>`the_mountain-epic-mood-129192.mp3`<br>`virtualvisualviews-dueling-music-box-horror-373912.mp3` |
| [upbeat](../../../assets/bgm/upbeat/) | `alex-morgan-gentle-baby-sleep-lullaby-dream-548647.mp3`<br>`alex-morgan-hanuman-devotional-song-548645.mp3`<br>`alex-morgan-nature-ambient-548640.mp3`<br>`tolsetmusic-talking-about-love-romantic-piano-background-music-542958.mp3` |

Jika Anda menetapkan `bgm_track`, semua klip memakai trek itu. Musik dimulai dari awal lagu, diulang bila perlu, dan mengikuti durasi akhir setelah pemangkasan jeda serta penambahan hook. Jika klip tidak memiliki audio, kedua mode hanya memutar musik. Instalasi workspace memeriksa SHA-256 dari [15 trek Studio](opensource-clipping/bgm_tracks.sha256) dengan total 78,2 MB. Anda tidak perlu melampirkan MP3.

Untuk `render.py` lokal, tambahkan `--bgm-mode ducking --bgm-track alex-morgan-peaceful-cafe-jazz-relaxing-coffee-shop-541031.mp3 --bgm-volume-percent 20`.

### Preset subtitle dan thumbnail berjudul

`subtitle_mode` mengatur tampilan subtitle di semua MP4 dalam satu job, termasuk bagian hook. Pilih `karaoke` (default) untuk menyorot kata yang sedang diucapkan, `plain` untuk teks statis dengan preset font yang sama, atau `off` untuk video tanpa subtitle tertanam. Bila sumber hanya menyediakan waktu per kalimat, karaoke menampilkan teks statis. Ketiga mode menghasilkan SRT dengan teks dan waktu yang sama bila klip berisi caption.

`words_per_sub` menetapkan batas 1–15 kata per entri subtitle (default 5) untuk semua klip, termasuk pembuka dan SRT. Agen membagi teks pada batas kata yang memiliki waktu sendiri dan mempertahankan batas segmen sumber. Teks yang hanya memiliki waktu per kalimat tetap utuh. Mengubah batas ini saat `reuse` akan mengelompokkan ulang teks menggunakan waktu asli tanpa memilih ulang cuplikan.

`font_style` berlaku untuk seluruh job dan bisa diganti per rentang. Jika dihilangkan, render baru memakai `CLASSIC` dan mode `reuse` mempertahankan preset tersimpan. Untuk menggunakan gaya Studio bernama `DEFAULT`, kirim `"font_style": "DEFAULT"` secara eksplisit.

| Preset | Subtitle | Judul thumbnail |
|---|---|---|
| `CLASSIC` | DejaVu Sans Bold | DejaVu Sans |
| `DEFAULT` | Montserrat Black | Montserrat Medium |
| `STORYTELLER` | Inter | Lora Bold |
| `HORMOZI` | Montserrat | Anton |
| `CINEMATIC` | Roboto | Bebas Neue |

Keempat preset Studio mengikuti ukuran dan margin dari [konfigurasi Studio](../../../clipping/config.py). Pada video vertikal 720 × 1280, ukuran font ASS adalah 60 dan margin bawah 300. Mode karaoke menyorot kata aktif dengan warna kuning sesuai waktu kata dari sumber. Mengganti preset tidak mengubah teks maupun waktu SRT.

#### Animasi kata dari Studio

Sejak 0.55.0, Studio dan Starwish memakai [modul tipografi bersama](../../../clipping/typography_core.py) untuk font, skala kata, pemenggalan baris, animasi, dan warna karaoke. Starwish memperhitungkan lebar kata saat animasi mencapai ukuran terbesar agar baris tetap di tempatnya.

Aktifkan `advanced_text` untuk klip utama dan `advanced_text_hook` untuk hook tunggal atau Hook V2. Keduanya mati secara bawaan. Opsi khusus hook hanya berlaku bila klip memang memiliki hook.

- Dalam mode `plain`, kata muncul saat diucapkan. Kata pilihan bisa membesar lalu kembali ke ukuran target (`bounce_pop`) atau naik dari bawah (`stagger_up`).
- Dalam mode `karaoke`, baris tetap terlihat. Kata pilihan memakai ukuran dan font yang dipilih, sedangkan warna kuning mengikuti kata yang sedang diucapkan.
- Tanpa waktu per kata, baris tetap statis. Mode `off` melewati pemilihan kata dan penempelan subtitle. SRT tidak berisi efek visual.

Pada render baru dengan paket lengkap, model memilih hingga enam kata dari dialog tiap klip. Agen menyimpan `typography_plan` dan asalnya di `metadata.json`. Paket manual dan render ulang tanpa rencana tersimpan memakai aturan lokal yang memprioritaskan singkatan, angka, dan kata panjang. Aturan ini juga dipakai bila proses Qwen tidak memberikan pilihan.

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

Pada mode otomatis, model memberi judul untuk setiap thumbnail. Untuk merender ulang, salin waktu dan judul dari metadata hasil sebelumnya ke `ranges`. Satu rentang dapat mengganti preset job. Rentang tanpa judul tetap memakai frame pertama.

Sejak 0.50.0, Studio dan Starwish memakai [thumbnail_core.py](../../../clipping/thumbnail_core.py). Untuk thumbnail berjudul, keduanya memilih detik ke-5 atau titik tengah bagian utama, mana yang lebih awal. Perhitungan ini melewati jeda yang dipotong dan mengabaikan durasi hook serta narasi pembuka. Misalnya, jika kita membuang detik 1–3 dari klip enam detik, titik tengah hasil edit jatuh pada detik ke-4 sumber.

Judul putih dengan garis tepi hitam tampil di tengah gambar yang digelapkan. Modul mengukur lebar teks sesuai font, menyeimbangkan baris, dan mengecilkan huruf bila perlu agar judul panjang tetap muat. Margin kiri dan kanan masing-masing 6% dari lebar gambar. Starwish memakai font judul sesuai tabel preset di atas. Studio tetap mengikuti `file_font_thumbnail` (bawaan Montserrat Black).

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

Sejak versi `0.45.0`, Studio dan Starwish memakai [subtitle_core.py](../../../clipping/subtitle_core.py) untuk membersihkan fragmen JSON3, mengelompokkan kata dan menghitung interval karaoke. Penanda yang terbelah seperti `[mu` dan `sic]` dibersihkan tanpa menggeser waktu kata di sekitarnya. Starwish menerapkan batas 1–15 kata (default 5) per kelompok setelah memotong rentang. Kelompok tetap mengikuti batas cue sumber.

Sejak versi `0.56.0`, Studio dan tool YouTube di Starwish juga memakai parser JSON3 yang sama. Jika YouTube memperbarui teks pada waktu mulai yang sama, parser memakai versi terakhir. Baris sebelumnya berakhir paling lambat saat baris berikutnya mulai. Parser menghitung batas tiap kata dalam milidetik pada video sumber sebelum mengubahnya ke detik. Waktu SRT dihitung dari awal klip setelah rentang dipotong.

Pada Starwish, sorotan berhenti saat kata selesai atau kata berikutnya mulai, termasuk pada tipografi kinetik. Teks tetap terlihat saat jeda. Jika penanda waktu kata tidak lengkap, berulang, atau di luar baris, Starwish menampilkan kalimat utuh tanpa sorotan. Studio dapat memperkirakan waktu kata di antara batas yang diketahui. Karaoke klasik Studio tetap menahan sorotan sampai kata berikutnya.

### Sumber subtitle dan Whisper

Atur `subtitle_source` untuk seluruh job. Transkrip yang sama dipakai untuk pemilihan highlight, subtitle dan SRT. Jika Anda hanya ingin menghilangkan teks dari gambar, gunakan `"subtitle_mode": "off"`.

| `subtitle_source` | Perilaku |
| --- | --- |
| `auto` (default) | Utamakan subtitle YouTube. Jika tidak ada trek yang dapat dipakai, transkripsikan seluruh audio dengan Whisper. Jika suatu klip sama sekali tidak tercakup, coba Whisper pada rentang itu. MP4 bersuara, Google Drive, TikTok, dan Instagram langsung memakai Whisper. |
| `youtube` | Wajib memakai subtitle YouTube. Job berhenti jika sumber berasal dari luar YouTube, trek tidak tersedia, atau salah satu klip tidak memiliki subtitle. |
| `whisper` | Lewati pengambilan subtitle YouTube dan transkripsikan audio sumber secara langsung. Berlaku juga untuk MP4. |

Jika menyalin konfigurasi Studio, `"use_dlp_subs": true` setara dengan `auto` dan `false` setara dengan `whisper`. Pilih salah satu pengaturan sumber. Saat `reuse` aktif, hilangkan seluruh pengaturan sumber, bahasa, model, dan perangkat agar agen menggunakan transkrip tersimpan.

`subtitle_language` menerima kode dua huruf seperti `id` dan `en`. Agen menggunakannya untuk memilih trek YouTube dan memberi petunjuk bahasa ucapan kepada Whisper. Jika dihilangkan, agen mengutamakan bahasa asli dan Whisper mendeteksi bahasa audio.

Contoh berikut mengabaikan subtitle bawaan dan memakai Whisper kecil pada CPU untuk podcast bahasa Indonesia.

```json
{
  "params": {
    "youtube_url": "https://www.youtube.com/watch?v=D5MnF6tq8ao",
    "ranges": [{"start": "03:12", "end": "03:52"}],
    "subtitle_source": "whisper",
    "subtitle_language": "id",
    "whisper_model": "small",
    "whisper_device": "cpu"
  }
}
```

**Model.** `whisper_model` memakai `medium` secara default. Model ini sudah tersedia di build. Saat transkripsi memerlukannya, agen mengunduh model alternatif dari revisi tetap ke folder sementara job dan mencocokkan SHA-256 `model.bin`. Perkiraan ukuran unduhan adalah 148 MB untuk [base](https://huggingface.co/Systran/faster-whisper-base/tree/main), 486 MB untuk [small](https://huggingface.co/Systran/faster-whisper-small/tree/main), dan 3,09 GB untuk [large-v3](https://huggingface.co/Systran/faster-whisper-large-v3/tree/main). Sediakan ruang tambahan untuk media dan hasil render. Jika unduhan gagal atau ruang kurang, gunakan `medium`. Audio dan transkrip tetap diproses di workspace.

**Perangkat.** `whisper_device` menerima `auto` (default), `cpu` atau `cuda`. Mode otomatis memilih CUDA FP16 saat GPU terdeteksi dan CPU INT8 pada mesin CPU. Opsi `cuda` memerlukan GPU saat Whisper dijalankan. Memilih `cpu` hanya mengatur Whisper. Permintaan GPU workspace dan perangkat Qwen tetap mengikuti konfigurasi agen.

**Pemeriksaan hasil.** Di `metadata.json`, `subtitle_source` menunjukkan mode permintaan dan `caption_source` menunjukkan sumber aktual per klip. Jika Whisper dipakai, periksa `whisper_model`, `whisper_device` dan `whisper_compute_type` untuk melihat hasil aktual. `transcript.json` mencatat data serupa pada trek penuh atau pada `supplements` untuk rentang tambahan. [Pemilihan sumber](opensource-clipping/workspace_job.py)

| Hasil | Cara membacanya |
| --- | --- |
| MP4 dan SRT | Subtitle ditanam pada gambar agar langsung terlihat saat MP4 diputar. Klip dengan subtitle juga mendapat `clip.srt`, `clip_2.srt`, `clip_3.srt` dan seterusnya. Mulai klip keempat, cari SRT dalam `clips_extra.zip`. Waktu SRT dihitung dari awal **klip**. Kata dengan penanda waktu dapat disorot sebagai karaoke. |
| `transcript.json` | Waktu dalam detik dihitung dari awal **video sumber**. `source` dan `language` menjelaskan asal teks. `coverage` bernilai `full_source` untuk job versi ini. `supplements` berisi hasil tambahan untuk rentang tertentu. |
| `metadata.json` | Untuk setiap klip, periksa `caption_source` (`youtube_manual`, `youtube_auto`, `whisper_cuda`, `whisper_cpu` atau `none`), `caption_language` dan nama SRT pada `subtitle`. `caption_count` menghitung entri yang tertulis di SRT setelah pembulatan ke milidetik. `word_timed_cues` menghitung berapa di antaranya yang memiliki waktu per kata. |

Untuk memeriksa sinkronisasi, putar MP4 dan cocokkan awal kata yang terdengar dengan teks di awal, tengah, dan akhir klip. Misalnya, kalimat yang mulai pada 06:03 di video sumber seharusnya tampil sekitar 00:03 pada klip 06:00–06:45. Isi SRT bisa diperiksa terpisah dari MP4.

Untuk meminta sumber YouTube tepat 1080p, gunakan `"source_height": 1080, "exact_source_height": true`. Tool mengirim MP4 dalam bagian berurutan hingga 32 MiB. Workspace menggabungkan bagian itu dan mencocokkan ukuran serta SHA-256 sebelum membaca transkrip. Jika resolusi yang diminta tidak muat, permintaan berhenti. Tanpa opsi tersebut, agen tetap memilih resolusi tertinggi yang muat di bawah atau sama dengan batas.

## Bagaimana Starwish menjalankannya?

1. Pelanggan mengirim permintaan dan sumber video. Starwish menyiapkan dua mesin virtual untuk job tersebut. [Kontrak job](https://starwish.ing/docs/job-contract.md)
2. Di mesin pengendali, [harness Python](opensource-clipping/harness.py) membaca parameter permintaan. Starwish memberikan token internal untuk job itu agar harness dapat memanggil `run_command` di mesin kerja. Untuk Qwen lokal, tidak ada kunci AI yang perlu disiapkan. Untuk provider eksternal, pemilik agen mendaftarkan kunci di Starwish.
3. Manifest meminta NVIDIA T4 dengan VRAM 16 GB. Mesin kerja membaca MP4 dari `/job/input/` atau membaca video penuh hasil unduhan tool sesuai platform dari `/job/tool-output/`. Pada konfigurasi standar, Whisper dan Qwen memakai GPU secara bergantian. FFmpeg memakai CPU secara default, dengan opsi NVENC untuk encoding. Agen memeriksa durasi, format serta kemampuan dekode hasil. [Program mesin kerja](opensource-clipping/workspace_job.py) · [Spesifikasi GPU](https://starwish.ing/docs/gpu)
4. Starwish memeriksa hasil di `/job/output/` untuk menentukan penyelesaian job. Setelah agen terbit, pelanggan dapat memesannya dengan harga dalam *stars* dan batas waktu yang tercantum pada listing. [Kontrak hasil](https://starwish.ing/docs/job-contract.md)

## Dependensi, akses, dan isi paket

Untuk narasi, kedua build mengambil bobot asli ONNX Supertonic 3, empat preset suara, dan lisensi model dari revisi yang dipatok. Tambahan aset sekitar 400 MB. Build memverifikasi [SHA-256 berkas suara](opensource-clipping/voiceover.sha256). Model menggunakan ONNX Runtime CPU yang sudah menjadi dependensi workspace. Lihat [lisensi model](https://huggingface.co/Supertone/supertonic-3/blob/3cadd1ee6394adea1bd021217a0e650ede09a323/LICENSE) sebelum distribusi.

Build menambahkan sekitar 496 MB untuk [bobot ONNX Sortformer](https://huggingface.co/ardaminsin/diar_streaming_sortformer_4spk-v2.1-onnx) dan Face Landmarker. Berkas model beserta pemberitahuan dan lisensi NVIDIA diperiksa dengan SHA-256. Model memakai ONNX Runtime CPU dan MediaPipe di workspace. Audio dan gambar diproses secara lokal tanpa token model. Lisensi model terpisah dari lisensi proyek.

Secara default, pengendali hanya memakai pustaka bawaan Python. Saat Starwish membangun mesin kerja, manifest memasang FFmpeg, ffprobe, font subtitle dan Faster-Whisper. Tool `youtube-source` memakai yt-dlp untuk YouTube. Tool `public-source` memakai gdown untuk Google Drive dan yt-dlp untuk TikTok serta Instagram. Build memakai satu salinan pustaka CUDA untuk Whisper dan llama.cpp. Model Whisper medium, berkas Qwen GGUF 2,50 GB dan biner llama.cpp diambil dari rilis tetap dan diperiksa dengan SHA-256. Setup otomatis mencatat pemakaian disk dan berhenti jika melebihi 15 GB (15.000.000.000 byte). Dalam mode Qwen, model dimuat dari disk dan transkrip dianalisis di mesin kerja. Sumber daring, model Whisper alternatif dan inferensi eksternal memerlukan koneksi jaringan saat digunakan. [Resep build](opensource-clipping/agent.yaml)

Setiap profil memiliki `.starwishignore` yang hanya mengizinkan berkas paket. Simpan kredensial dan hasil render di luar folder build. [Daftar berkas utama](opensource-clipping/.starwishignore) mencakup manifest, kode, daftar dependensi, video uji sintetis dan [salinan lisensi MIT proyek](opensource-clipping/LICENSE). Agen dapat memproses lampiran tanpa API key, cookie atau Kaggle.

Paket memakai daftar versi dan SHA-256 wheel PyPI terpisah untuk tool YouTube, tool publik, workspace dan CUDA. Hanya build dengan LiteLLM yang menyertakan `requirements-litellm.txt`. Resolusi ditujukan untuk CPython 3.11.5–3.13 di Linux x86-64. Saat memperbarui dependensi, cocokkan versi LiteLLM dengan `requirements/litellm.txt`, periksa dependensi transitif dan hash wheel untuk setiap versi Python, lalu uji build Linux. Paket APT mengikuti distribusi mesin Starwish. [Pemeriksaan ukuran](opensource-clipping/install_check.sh) berjalan setelah instalasi di ketiga profil, termasuk manual.

Sejak 0.57.2, installer menempatkan dependensi Python dari `requirements-workspace.txt` di `/opt/osc-render-deps`. Pemeriksaan saat instalasi, proses render, dan worker AI memakai direktori ini melalui `PYTHONPATH`. Paket Python bawaan Debian tetap utuh.

## Modul core yang dipakai bersama

Pada versi 0.52.0, [studio_core.py](opensource-clipping/studio_core.py) memuat empat modul dari `clipping/studio/` untuk dynamic split, mixing BGM, bitrate FFmpeg, dan edge glow. Pengendali Starwish memeriksa pengaturan watermark dengan modul ringan yang disertakan dalam paket. Pemeriksaan ini dapat berjalan tanpa OpenCV dan Pillow.

- **Lokal** memakai modul dari checkout repo. Perubahan aturan di [visual_layout.py](../../../clipping/studio/visual_layout.py) langsung berlaku pada proses render lokal berikutnya.
- **Workspace Starwish** mengambil modul dari revisi GitHub yang dikunci di [install_render.sh](opensource-clipping/install_render.sh). Paket manual memerlukan empat modul Studio dan `config.py`. Paket lengkap dan paket provider juga mengambil `metadata.py` serta lima modul provider. Build berhenti jika SHA-256 berkas berbeda dari [daftar checksum](opensource-clipping/clipping_core.sha256).

Saat memperbarui modul yang diambil dari GitHub, pastikan revisinya sudah tersedia di sana, lalu perbarui `project_url` dan checksum yang terdampak. Bangun ulang workspace agar memakai revisi baru.

Dua belas modul bersama disertakan langsung dari checkout lokal agar perubahan dapat diuji sebelum rilis di GitHub.

- [Subtitle](../../../clipping/subtitle_core.py), [Hook V2](../../../clipping/hook_core.py), [pemotongan jeda](../../../clipping/trim_core.py), dan [B-roll](../../../clipping/broll_core.py)
- [Narasi](../../../clipping/voiceover_core.py), [thumbnail](../../../clipping/thumbnail_core.py), [gerakan kamera](../../../clipping/framing_core.py), dan [watermark](../../../clipping/watermark_core.py)
- [Rasio video dan tata letak subtitle](../../../clipping/render_layout_core.py), [efek video](../../../clipping/video_effects_core.py), [tipografi](../../../clipping/typography_core.py), dan [waktu bicara](../../../clipping/speaker_core.py)

Dari akar repo, siapkan paket utama di direktori baru dengan Python dan PyYAML. Semua profil menyiapkan 13 pasang modul dan checksum (12 modul media dan kontrak Python v1), memeriksa akhir baris LF pada tool Linux, lalu mengimpor harness secara terisolasi. Jalur lama `python extension/agent/starwish/prepare_core.py` tetap menyiapkan modul di folder sumber. Git mengabaikan salinan hasil build. Pastikan sumber di `clipping/contracts.py` dan `clipping/*_core.py`, builder, daftar dependensi dan checksum aset ikut tersimpan bersama kode agen.

```sh
python extension/agent/starwish/prepare_core.py --output ../osc-full
python extension/agent/starwish/prepare_core.py --check ../osc-full
```

Ganti `../osc-full` dengan folder hasil build manual atau provider untuk memeriksa profil tersebut. Ulangi build setelah mengubah sumber. Pemeriksaan ini lokal dan melengkapi `starwish doctor`, yang bisa menerima folder tanpa modul hasil build. Tool YouTube hanya membutuhkan `subtitle_core.py` untuk pengolahan subtitle.

Untuk memeriksa modul bersama dan ketiga profil paket secara lokal, jalankan perintah berikut dari akar repo.

```sh
python -m pytest tests/test_render_layout_core.py tests/test_starwish_studio_core.py
python -m pytest tests/test_typography_core.py tests/test_starwish_kinetic.py
python -m pytest tests/test_speaker_core.py tests/test_starwish_speaker_focus.py tests/test_starwish_framing.py
python -m pytest tests/test_video_effects_core.py tests/test_starwish_video_effects.py tests/test_hook_core.py tests/test_starwish_hook_v2.py
python -m pytest tests/test_watermark_core.py tests/test_starwish_image_watermark.py tests/test_starwish_cpu_render.py -k watermark
python -m pytest tests/test_framing_core.py tests/test_starwish_framing.py
python -m pytest tests/test_thumbnail_core.py
python -m pytest tests/test_voiceover_core.py tests/test_starwish_voiceover.py
python -m pytest tests/test_broll_core.py tests/test_starwish_cpu_render.py -k broll
python -m pytest tests/test_trim_core.py tests/test_starwish_silence_trim.py tests/test_starwish_preview_pause.py tests/test_starwish_reuse.py
python -m pytest tests/test_hook_core.py tests/test_starwish_hook_v2.py tests/test_subtitle_core.py tests/test_starwish_caption_timing.py
```

## Urutan uji setelah Anda menyetujui instalasi dan unggah

1. Pasang CLI `starwish` di Linux atau WSL pada Windows. Untuk alur listing, dokumentasi meminta login akun Starwish melalui browser dengan izin `hire,publish,credentials`. Ini otorisasi akun untuk CLI. [Panduan CLI resmi](https://starwish.ing/agent.md)
2. Dari akar repositori, siapkan modul bersama lalu periksa manifest dan keberadaan file uji secara lokal.

   ```sh
   python extension/agent/starwish/prepare_core.py --output ../osc-full
   starwish doctor ../osc-full --json
   ```

3. Jalankan satu job pengembangan pada workspace T4 Starwish dengan [video sintetis 60 detik](opensource-clipping/fixtures/color-bars.mp4). Perintah ini mengirim paket agen dan input ke Starwish. Putar hasilnya, periksa bahwa pola warna bergerak, lalu cocokkan gambar awal dan durasinya dengan metadata. Untuk memeriksa Whisper, gunakan MP4 tahap 1 berdurasi 45 detik, kirim tanpa URL dengan rentang 0 hingga 45. Periksa audio, SRT, nilai `caption_source=whisper_cuda`, dan baris `Whisper medium: cuda, float16` di log. Opsi URL YouTube dapat dicoba terpisah agar kegagalan akses sumber mudah dibedakan dari kegagalan render.

   ```sh
   printf '%s\n' '{"ranges":[{"start":0.2,"end":59.6}]}' > ../osc-sample.json
   starwish dev ../osc-full "Render the default portrait clip" --file ../osc-full/fixtures/color-bars.mp4 --params @../osc-sample.json --json
   ```

   Untuk menguji seleksi otomatis, simpan contoh JSON yang hanya berisi `youtube_url` sebagai `params.json` di luar folder paket. Jalankan `starwish dev ../osc-full "Select one highlight" --params @params.json --json`. Periksa `selection_mode=automatic`, judul, alasan, durasi 20–60 detik dan jumlah bagian yang dinilai di metadata. Cocokkan adegan awal dan akhir dengan waktu video sumber. Untuk uji manual, isi juga `ranges` dan gunakan perintah yang sama.

   [Starwish](https://starwish.ing/docs/gpu) menunggu T4 hingga 5 menit. Jika T4 tetap tidak tersedia, job berakhir sebelum agen berjalan. Untuk dev, test dan publish, kuota GPU pengembang adalah 50 menit per bulan dengan batas 10 menit GPU per job. Untuk pesanan pelanggan, Starwish memakai batas waktu di manifest.

   Agen 0.57.3 menetapkan `max_response_time: 15m` agar tersedia hingga 5 menit untuk antrean GPU dan 10 menit untuk pemrosesan. Batas internal agen tetap 600 detik sejak harness memulai sesi MCP. Waktu ini mencakup unduhan, analisis, render dan cadangan 35 detik untuk penyerahan hasil. Batas internal berlaku juga untuk render manual, provider eksternal dan `reuse`.

   Jika render gagal, jalankan `starwish logs <job_id> --json` untuk melihat tahap yang gagal, kode keluar, dan bagian akhir pesan error FFmpeg. Pada jalur Qwen lokal, jika Starwish mengembalikan `relay.malformed` untuk perintah render, harness memeriksa status perintah yang sama sampai batas waktu perintah semula. Log membedakan tahap verifikasi sumber, pembacaan subtitle, seleksi model, dan render tiap klip. Job hanya dianggap selesai jika workspace mengonfirmasi proses render berhasil.

4. [Manifest](opensource-clipping/agent.yaml) menetapkan harga [500 stars (US$0,50) per permintaan](https://starwish.ing/docs/agent-yaml) dan batas waktu 15 menit. Untuk memeriksa paket rilis secara lokal, jalankan `python extension/agent/starwish/prepare_core.py --output ../osc-release --release` dengan direktori tujuan baru. Perintah `starwish test ../osc-release --json` menjalankan job sungguhan untuk menilai kriteria `must` di manifest. [Prosedur pengujian](https://starwish.ing/docs/testing.md)
5. Publikasi memerlukan persetujuan tersendiri. Perintah `starwish publish` menjalankan kembali suite dan memasang versi di marketplace jika semua uji lulus. [Proses publikasi](https://starwish.ing/docs/build-an-agent.md)
