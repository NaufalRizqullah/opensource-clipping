# Referensi CLI

[README Indonesia](README_ID.md) · [English](CLI_REFERENCE.md) · **Bahasa Indonesia**

Jalankan `python main.py --help` untuk melihat opsi di versi yang Anda pakai. Panduan ini mencakup [CLI pemotongan video](../main.py). [Kode pengaturan CLI](../clipping/config.py) menentukan opsi yang diterima. Pengaturan notebook, variabel lingkungan, dan profil AI bisa mengubah nilai bawaan di bawah.

```bash
python main.py --url "VIDEO_URL" --clips 3 --ratio 9:16
```

Ganti `VIDEO_URL` dengan tautan video. Apit URL dan jalur berkas dengan tanda petik jika mengandung spasi atau karakter khusus. Opsi seperti `--cleanup-source` cukup ditulis tanpa nilai. **Nonaktif** berarti opsi tersebut tidak dipakai. Misalnya, subtitle tetap tampil jika `--no-subs` nonaktif.

**Cari berdasarkan topik**

- [Sumber dan batch](#sumber-dan-batch) · [Kualitas video](#kualitas-video) · [Transkripsi dan subtitle](#transkripsi-dan-subtitle)
- [Penyedia dan model AI](#penyedia-dan-model-ai) · [vLLM lokal](#vllm-lokal) · [Analisis transkrip dan pemulihan](#analisis-transkrip-dan-pemulihan) · [Anggaran token dan kuota](#anggaran-token-dan-kuota)
- [Tata letak gaming](#tata-letak-gaming) · [Kamera podcast](#kamera-podcast) · [Pelacakan wajah](#pelacakan-wajah) · [Pratinjau dan pemeriksaan](#pratinjau-dan-pemeriksaan)
- [Pembuka dan pemangkasan](#pembuka-dan-pemangkasan) · [Musik dan efek](#musik-dan-efek) · [Narasi](#narasi) · [Watermark](#watermark)

## Sumber dan batch

| Opsi | Bawaan | Penggunaan |
|---|---|---|
| `--help`, `-h` | — | Tampilkan bantuan lalu keluar. URL tidak diperlukan. |
| `--url`, `-u` | Wajib | Masukkan satu atau beberapa URL setelah satu `--url`. Pisahkan dengan spasi. CLI memprosesnya secara berurutan. |
| `--source` | `youtube` | Pilih satu platform untuk seluruh batch. Pilihannya `youtube`, `tiktok`, `instagram`, `gdrive`. |
| `--tiktok` | Nonaktif | Opsi lama. Gunakan `--source tiktok`. Jika keduanya dipakai, opsi lama mengesampingkan `--source`. |
| `--yt-cookies` | — | Berikan nama peramban seperti `firefox` atau jalur berkas `cookies.txt` berformat Netscape kepada yt-dlp. Simpan berkas ini secara privat. |
| `--clips`, `-n` | `7` | Masukkan bilangan bulat positif untuk jumlah klip per video. AI bisa menemukan lebih sedikit momen yang layak. |
| `--source-height` | `max` | Gunakan `max` untuk kualitas tertinggi yang tersedia atau batasi tinggi unduhan dengan bilangan bulat positif seperti `720` atau `1080` piksel. |
| `--cleanup-source` | Nonaktif | Hapus MP4 unduhan, subtitle JSON3 sumber, dan audio sementara setelah semua klip terpilih tersimpan, sebelum URL berikutnya. Sumber tetap ada jika render gagal, hanya selesai sebagian, atau tidak menghasilkan klip. |
| `--reuse-source-video` | — | Baca MP4 yang sudah ada dan tidak kosong. Sertakan tepat satu URL asli. Jalankan dari direktori kerja baru. MP4 harus berada di luar folder `outputs/` yang baru dan tidak boleh langsung di direktori kerja tersebut. Jangan gabungkan dengan `--cleanup-source`. |

**Hemat ruang saat memproses banyak video.** Setiap video mendapat folder sendiri di `outputs/`. CLI menulis `outputs/batch_manifest.json` saat batch berakhir. Jika hanya ada satu URL, hasil langsung masuk ke `outputs/`. [Notebook gaming Kaggle](../notebooks/opensource-clipping-gaming.ipynb) mengaktifkan pembersihan secara bawaan untuk unduhan baru.

```bash
python main.py --url "URL_1" "URL_2" --clips 3 --source-height 1080 --cleanup-source
```

**Coba lagi setelah analisis AI gagal.** Buka direktori kerja baru dan ganti jalur contoh dengan lokasi skrip serta video yang tersimpan. Biarkan berkas `video_asli.*.json3` di sebelah MP4. Perintah ini memakai kembali video dan menjalankan analisis di direktori baru.

```bash
python "/path/to/main.py" --url "VIDEO_URL" --reuse-source-video "/previous/video_asli.mp4" --use-dlp-subs --clips 3
```

## Kualitas video

| Opsi | Bawaan | Penggunaan |
|---|---|---|
| `--ratio`, `-r` | `9:16` | Pilih rasio aspek hasil video dari `9:16`, `16:9`, `1:1`, `3:4`, `4:5`. |
| `--render-height` | `1080` | Tentukan sisi pendek dalam piksel. Untuk `9:16`, nilai `1080` menghasilkan 1080×1920. Gunakan `source` untuk memakai tinggi video sumber sebagai sisi pendek. |
| `--video-bitrate` | `auto` | Pilih `auto` agar mengikuti resolusi atau tentukan target seperti `8M`. |
| `--video-cq` | `23` | Atur kualitas konstan NVENC. Nilai lebih rendah mempertahankan detail dan biasanya memperbesar berkas. |
| `--video-crf` | `20` | Atur faktor kualitas libx264. Nilai lebih rendah mempertahankan lebih banyak detail. |
| `--video-preset` | `auto` | Gunakan `auto` atau pilih preset sesuai encoder, misalnya `p4` untuk NVENC atau `fast` untuk libx264. |
| `--video-scale-algo` | `lanczos` | Pilih algoritma pengubahan ukuran dari `lanczos`, `bicubic`, `bilinear`, `area`. |
| `--video-sharpen` | Nonaktif | Terapkan sedikit penajaman gambar saat render. |

## Penyedia dan model AI

Untuk pengaturan AI bersama, opsi `--ai-*` yang ditulis di perintah mendapat prioritas tertinggi, diikuti variabel lingkungan, profil, lalu nilai bawaan. Lihat [panduan penyedia AI](providers.md) untuk instalasi, kredensial, dan nama variabel lingkungan.

| Opsi | Bawaan | Penggunaan |
|---|---|---|
| `--ai-provider` | `gemini` | Pilih penyedia analisis dari `gemini`, `nvidia`, `vllm`, `litellm`. |
| `--ai-model` | Model penyedia | Tentukan ID model untuk penyedia yang dipilih. Opsi ini mengesampingkan opsi model khusus penyedia. |
| `--ai-profile` | — | Muat [profil](../clipping/providers/profiles) berdasarkan nama. Tersedia `gemini-default`, `groq-gpt-oss-120b` dan `vllm-local`. Pastikan penyedia sesuai dengan profil. |
| `--gemini-model` | `gemini-3-flash-preview` | Pilih model Gemini. Siapkan `GOOGLE_API_KEY` untuk permintaan ke layanan. |
| `--gemini-fallback-model` | `gemini-2.5-flash` | Pilih model cadangan untuk narasi Gemini dan klien lama. Analisis highlight tetap memakai model yang dipilih. |
| `--nvidia-model` | `deepseek-ai/deepseek-v4-pro` | Tentukan ID model NVIDIA NIM. Analisis melalui layanan ini memerlukan `NVIDIA_API_KEY`. |
| `--litellm-model` | `LITELLM_MODEL` | Gunakan ID dengan awalan penyedia seperti `groq/openai/gpt-oss-120b`. Pasang dependensi di `requirements/litellm.txt` dan siapkan kunci penyedia. |

## vLLM lokal

Jalankan server terlebih dahulu. CLI mengakses model yang disajikan server. Lihat [panduan vLLM di Kaggle](KAGGLE_VLLM.md) untuk pengaturan server.

| Opsi | Bawaan | Penggunaan |
|---|---|---|
| `--vllm-model` | `google/gemma-4-E2B-it-qat-w4a16-ct` | Samakan dengan ID atau alias model di server. `VLLM_MODEL` menggantikan nilai bawaan. |
| `--local-base-url` | `http://127.0.0.1:8001` | Tentukan URL server dengan atau tanpa akhiran `/v1`. Bisa juga melalui `VLLM_BASE_URL`. |
| `--local-max-tokens` | `4096` | Atur batas token keluaran vLLM. Bisa juga melalui `VLLM_MAX_TOKENS`. Opsi `--ai-max-output-tokens` mendapat prioritas untuk analisis bersama. |
| `--local-context-limit` | — | Batasi konteks klien dalam token, bisa juga melalui `VLLM_CONTEXT_LIMIT`. Batas server tetap berlaku. |
| `--local-timeout` | `900` | Atur batas waktu vLLM dalam detik, termasuk percobaan ulang. Bisa juga melalui `VLLM_TIMEOUT`. |
| `--vllm-chunk-transcript` | Nonaktif | Opsi lama yang setara dengan `--ai-chunk-mode always` untuk semua penyedia. Opsi `--ai-chunk-mode` yang ditulis langsung lebih diutamakan. |
| `--vllm-shortlist` | Nonaktif | Beri peringkat kandidat dari seluruh bagian transkrip, lalu buat metadata untuk satu pemenang. Wajib memakai `--ai-provider vllm --clips 1`. |

```bash
python main.py --url "VIDEO_URL" --ai-provider vllm --clips 1 --vllm-shortlist --whisper-device cpu
```

## Analisis transkrip dan pemulihan

| Opsi | Bawaan | Penggunaan |
|---|---|---|
| `--ai-chunk-mode` | `auto` | `auto` membagi transkrip panjang saat perlu. `always` membaginya jika memungkinkan. `off` mempertahankan transkrip utuh dan mematikan pembagian saat batas terlampaui. |
| `--ai-strategy` | `auto` | `full` meminta metadata untuk setiap bagian. `shortlist` memberi peringkat kandidat terlebih dahulu dan hanya meminta metadata pemenang. `auto` memilih strategi sesuai permintaan. |
| `--ai-chunk-overlap` | `300` | Tentukan perkiraan jumlah token yang diulang di dua bagian berurutan. Gunakan `0` agar tidak ada tumpang tindih. |
| `--ai-shortlist-candidates` | `3` | Tentukan jumlah kandidat yang diminta dari tiap bagian sebelum seleksi akhir. |
| `--no-replay-heatmap` | Nonaktif | Abaikan [bagian yang sering diputar ulang di YouTube](YOUTUBE_REPLAY_HEATMAP_ID.md). Secara bawaan AI memakai data ini jika tersedia. |
| `--ai-resume` | Nonaktif | Lanjutkan bagian analisis yang cocok dari `ai_checkpoint.json` di folder hasil yang sama. Transkrip, model, dan pengaturannya harus sesuai. |
| `--load-gemini-json` | Nonaktif | Lewati seleksi highlight dengan membaca `gemini_response.json` dari folder hasil tiap video. Namanya sama untuk semua penyedia. Narasi masih bisa memanggil model. |

**Berkas apa yang masih ada?** Gunakan `--reuse-source-video` untuk MP4 yang tersimpan, `--ai-resume` untuk analisis yang terputus, atau `--load-gemini-json` untuk hasil seleksi yang sudah lengkap. Dua opsi terakhir tetap memerlukan sumber video. Folder percobaan ulang yang baru belum berisi checkpoint lama.

## Anggaran token dan kuota

Sesuaikan batas dengan akun Anda. Keempat opsi kuota menerima bilangan bulat positif atau `unlimited`. Kuota yang tidak diisi dianggap belum diketahui. Pengaturan ini mengatur jadwal permintaan lokal dan tidak bisa menaikkan batas penyedia.

| Opsi | Bawaan | Penggunaan |
|---|---|---|
| `--ai-context-window` | — | Masukkan kapasitas konteks model yang sudah dipastikan, dalam token masukan dan keluaran. |
| `--ai-request-budget` | — | Batasi total token per permintaan, termasuk instruksi, transkrip, skema, alokasi keluaran, dan margin. |
| `--ai-max-output-tokens` | `2048` | Alokasikan token keluaran per permintaan analisis. Pengaturan penyedia atau profil bisa mengubah nilai bawaan. |
| `--ai-shortlist-max-tokens` | `512` | Atur batas token keluaran untuk seleksi kandidat. Batas ini tidak bisa melampaui alokasi keluaran analisis. |
| `--ai-safety-margin` | `64` | Sisakan setidaknya sejumlah token ini pada setiap permintaan. Nilai boleh nol atau bilangan bulat positif. |
| `--ai-request-byte-limit` | — | Batasi ukuran pesan dan skema setelah serialisasi, dalam byte. Masukkan bilangan bulat positif atau `unlimited`. |
| `--ai-tpm` | — | Batasi token per menit. |
| `--ai-rpm` | — | Batasi permintaan per menit. |
| `--ai-tpd` | — | Batasi token per hari. |
| `--ai-rpd` | — | Batasi permintaan per hari. |
| `--ai-concurrency` | `1` | Catat jumlah permintaan serentak yang diinginkan. Penjadwal saat ini tetap mengirim satu per satu meski nilainya lebih dari `1`. |
| `--ai-request-timeout` | Sesuai penyedia | Atur batas waktu positif dalam detik untuk tiap panggilan AI. |
| `--ai-job-timeout` | — | Batasi durasi seluruh analisis AI satu video dalam detik, termasuk waktu tunggu dan percobaan ulang. vLLM memakai `--local-timeout` secara bawaan. |

```bash
python main.py --url "VIDEO_URL" --ai-chunk-mode auto --ai-request-budget 6000 --ai-max-output-tokens 2000 --ai-resume
```

**Jika permintaan gagal**, lihat jumlah percobaan dan waktu tunggu di `ai_run_meta.json`. Error sementara bisa memicu hingga dua percobaan ulang per permintaan. Status `paused_daily_quota` pada checkpoint berarti analisis video itu berhenti. Tunggu kuota tersedia kembali sebelum mengulang. Batch masih bisa berlanjut ke URL lain. Periksa `outputs/llm_usage.json` untuk melihat penggunaan lintas video.

## Transkripsi dan subtitle

| Opsi | Bawaan | Penggunaan |
|---|---|---|
| `--use-dlp-subs` | Nonaktif | Untuk YouTube, coba subtitle JSON3 manual atau otomatis sebelum memakai Whisper. Jika memakai `--reuse-source-video`, CLI mencari subtitle di sebelah MP4. Lewati opsi ini untuk platform lain. |
| `--whisper-model` | `medium` | Pilih model Faster-Whisper seperti `small` atau `medium`. |
| `--whisper-device` | `auto` | Pilihan perangkat Whisper adalah `cuda`, `cpu`, `auto`. Gunakan `cpu` agar GPU tersedia untuk model lokal. |
| `--whisper-compute-type` | `float16` | Pilih tipe komputasi seperti `float16`, `float32`, atau `int8`. Di CPU, CLI mengubah `float16` menjadi `int8`. |
| `--no-subs` | Nonaktif | Sembunyikan subtitle pada hasil render. Seleksi highlight tetap memakai transkrip. |
| `--no-karaoke` | Nonaktif | Tampilkan subtitle biasa tanpa menyorot kata yang sedang diucapkan. |
| `--words-per-sub` | `5` | Batasi jumlah kata dalam tiap kelompok subtitle. |
| `--font-style` | `HORMOZI` | Pilih gaya subtitle dari `DEFAULT`, `STORYTELLER`, `HORMOZI`, `CINEMATIC`. Gunakan huruf kapital seperti yang tertera. |
| `--advanced-text` | Nonaktif | Aktifkan animasi teks pada klip utama. |
| `--advanced-text-hook` | Nonaktif | Aktifkan animasi teks pada cuplikan pembuka. |

## Tata letak gaming

Gaming Split memerlukan `--ratio 9:16`. Jangan gabungkan dengan `--split-screen`, `--dynamic-split`, atau `--camera-switch`. Lihat contoh pemotongan dan pratinjau di [panduan Mode Gaming](GAMING_MODE_ID.md).

| Opsi | Bawaan | Penggunaan |
|---|---|---|
| `--layout` | `standard` | Gunakan `standard` untuk tampilan biasa atau `gaming-split` untuk menempatkan webcam di atas tampilan permainan. Empat opsi berikut berlaku untuk Gaming Split. |
| `--facecam-roi` | `auto` | Deteksi webcam di sisi video dengan `auto` atau isi `x:y:lebar:tinggi` dalam piksel sumber dari kiri atas. Lebar dan tinggi masing-masing minimal 2 piksel. Koordinat berlaku untuk setiap URL. |
| `--top-ratio` | `0.35` | Atur porsi tinggi webcam dengan angka lebih dari 0 dan kurang dari 1. Nilai `0.35` memberi webcam 35% tinggi bingkai. |
| `--auto-facecam-height` | Nonaktif | Sesuaikan tinggi panel atas dengan rasio webcam tiap klip. Opsi ini mengesampingkan tinggi manual. |
| `--game-crop` | `1:1` | Potong area tengah permainan menjadi `1:1` untuk cakupan lebih lebar atau `3:4` untuk tampilan lebih rapat sebelum mengisi panel bawah. |

```bash
python main.py --url "VIDEO_URL" --clips 3 --ratio 9:16 --layout gaming-split --auto-facecam-height --game-crop 1:1 --use-dlp-subs --no-hook
```

## Kamera podcast

Gunakan keluaran vertikal atau persegi. Pilih layar terbagi atau satu kamera yang berpindah. Jika keduanya diaktifkan, layar terbagi mendapat prioritas saat tersedia. Identifikasi pembicara lewat audio memerlukan `HF_TOKEN`. Contoh di bawah memakai jumlah wajah yang terlihat.

| Opsi | Bawaan | Penggunaan |
|---|---|---|
| `--split-screen` | Nonaktif | Tampilkan dua pembicara di panel terpisah. Sesuaikan tampilan dengan opsi layar terbagi di bawah. |
| `--dynamic-split` | Nonaktif | Bersama `--split-screen`, beralih antara satu layar penuh dan dua panel sesuai kondisi adegan. |
| `--split-trigger` | `diarization` | Gunakan `diarization` untuk mengikuti suara pembicara atau `face` untuk menghitung wajah yang terlihat. |
| `--diarization-speakers` | `auto` | Gunakan `auto` untuk memperkirakan jumlah pembicara secara visual atau isi jumlahnya, misalnya `3`, untuk pemisahan suara. |
| `--split-zoom` | `1.0` | Atur faktor pembesaran panel secara manual. Nilai `1.0` mempertahankan skala asli. |
| `--split-v-align` | `0.5` | Atur posisi vertikal panel dari `0.0` di atas, `0.5` di tengah, sampai `1.0` di bawah. |
| `--split-auto-zoom` | Nonaktif | Perbesar tiap panel secara otomatis agar terfokus pada satu pembicara. |
| `--split-max-zoom` | `2.5` | Batasi pembesaran oleh `--split-auto-zoom`. |
| `--camera-switch` | Nonaktif | Alihkan satu tampilan layar penuh ke pembicara aktif berdasarkan analisis suara. |
| `--switch-hold-duration` | `2.0` | Atur durasi minimum dalam detik sebelum kamera beralih ke pembicara lain. |
| `--switch-blend-duration` | `0.0` | Atur durasi transisi dalam detik. Gunakan `0` untuk perpindahan langsung atau `0.2` untuk transisi halus 200 milidetik. |

```bash
python main.py --url "VIDEO_URL" --ratio 9:16 --split-screen --dynamic-split --split-trigger face --split-auto-zoom
```

## Pelacakan wajah

| Opsi | Bawaan | Penggunaan |
|---|---|---|
| `--face-detector` | `mediapipe` | Pilih `mediapipe` untuk deteksi di CPU atau `yolo` agar bisa memakai GPU saat tersedia. |
| `--yolo-size` | `8m` | Pilih model untuk `--face-detector yolo` dari `8n`, `8s`, `8m`, `8n_v2`, `9c`. |
| `--static-crop` | Nonaktif | Gunakan potongan tengah tetap tanpa mengikuti wajah pada rasio `1:1`, `3:4`, atau `4:5`. |
| `--track-step` | `0.25` | Atur jeda antardeteksi wajah dalam detik. Nilai lebih besar mengurangi jumlah bingkai yang diperiksa. |
| `--track-deadzone` | `0.15` | Atur porsi bingkai tempat subjek bisa bergerak tanpa menggeser area potong. |
| `--track-smooth` | `0.30` | Atur seberapa cepat area potong mengikuti perpindahan wajah. |
| `--track-jitter` | `5` | Abaikan pergeseran kecil di bawah ambang ini dalam piksel. |
| `--track-snap` | `0.25` | Pindah langsung ke wajah baru jika jarak perubahan melebihi porsi lebar bingkai ini. |
| `--track-conf` | `0.55` | Atur ambang keyakinan YOLO saat mendeteksi wajah pada layar terbagi. Naikkan nilainya untuk menyaring deteksi yang lemah. |
| `--track-smooth-window` | `12` | Tentukan berapa bingkai yang dipakai untuk menghitung wajah sebelum tata letak dinamis berubah. |
| `--scene-cut-threshold` | `18` | Tentukan ambang perubahan adegan yang mengatur ulang pelacakan saat memakai `--dynamic-split --split-trigger face`. |
| `--track-iou-threshold` | `0.2` | Tentukan ambang tumpang tindih untuk menggabungkan kotak deteksi wajah ganda dari YOLO pada layar terbagi. |

## Pratinjau dan pemeriksaan

Pilih satu mode pratinjau. Gaming Split menolak kombinasi beberapa varian `--dev-mode`. Menyimpan pratinjau terpisah memerlukan ruang tambahan.

| Opsi | Bawaan | Penggunaan |
|---|---|---|
| `--dev-mode` | Nonaktif | Buat pratinjau pelacakan. Gaming Split menampilkan hasil deteksi dan kedua area potong. |
| `--dev-mode-with-output` | Nonaktif | Simpan klip akhir dan pratinjau pelacakan sebagai dua video terpisah. |
| `--dev-mode-with-output-merge` | Nonaktif | Gabungkan tampilan akhir dan pratinjau pelacakan secara berdampingan dalam satu video lebar. |
| `--box-face-detection` | Nonaktif | Gambar kotak kuning di sekitar wajah yang terdeteksi untuk memeriksa pelacakan. |
| `--track-lines` | Nonaktif | Gambar garis bantu dari kotak wajah ke tepi bingkai. |

## Pembuka dan pemangkasan

| Opsi | Bawaan | Penggunaan |
|---|---|---|
| `--no-hook` | Nonaktif | Matikan cuplikan pembuka standar. Jika `--hook-v2` juga dipakai, pembuka dari beberapa potongan tetap tampil. |
| `--hook-duration` | `3` | Tentukan durasi cuplikan pembuka standar dalam detik. Gunakan bilangan bulat. |
| `--hook-source` | — | Gunakan MP4 khusus dari jalur lokal atau URL Google Drive. |
| `--hook-source-start` | `0.0` | Mulai pembuka pada detik ini, dihitung dari awal MP4 khusus. |
| `--hook-v2` | Nonaktif | Buat pembuka dari beberapa cuplikan pendek dengan transisi kilatan atau glitch. Opsi ini diutamakan di atas pembuka standar. |
| `--hook-v2-items` | `3` | Tentukan jumlah cuplikan pendek yang diminta untuk Hook V2. Misalnya, gunakan `4` untuk empat momen. |
| `--hook-v2-style` | `controversial_fast_glitch` | Berikan petunjuk gaya kepada AI untuk memilih cuplikan pembuka. Apit petunjuk yang mengandung spasi dengan tanda petik. |
| `--white-flash-duration` | `0.12` | Atur durasi kilatan Hook V2 dalam detik. Nilai pecahan diperbolehkan. |
| `--no-segment-trim` | Nonaktif | Pertahankan seluruh rentang dari waktu awal hingga akhir klip terpilih. Daftar `keep_segments` dari AI akan diabaikan. |
| `--silence-trim` | Nonaktif | Minta AI memangkas jeda panjang lebih agresif. Biarkan pemangkasan segmen aktif agar opsi ini berlaku. |

```bash
python main.py --url "VIDEO_URL" --hook-v2 --hook-v2-items 4 --white-flash-duration 0.12 --silence-trim
```

## Musik dan efek

| Opsi | Bawaan | Penggunaan |
|---|---|---|
| `--no-broll` | Nonaktif | Lewati video sisipan dari Pexels. Untuk memakainya, siapkan `PEXELS_API_KEY` dan biarkan opsi ini nonaktif. |
| `--no-bgm` | Nonaktif | Matikan musik latar. Untuk menyediakan lagu, letakkan MP3 di [folder musik](../assets/bgm/README.md) yang sesuai. |
| `--bgm-mode` | `ducking` | Pilih `ducking` agar volume musik turun saat ada percakapan atau `background` agar volumenya tetap. |
| `--edge-glow` | Nonaktif | Perluas efek cahaya tepi dari pembuka narasi ke seluruh klip. |
| `--edge-glow-mode` | `smooth` | Pilih `default` untuk pengulangan sepuluh detik, `smooth` untuk menyesuaikan kecepatan pengulangan, atau `full` untuk merender efek sepanjang video tanpa pengulangan. |

## Narasi

| Opsi | Bawaan | Penggunaan |
|---|---|---|
| `--voiceover` | Nonaktif | Buat naskah komentar lalu ubah menjadi suara dengan `edge-tts`. Jika analisis memakai Gemini atau NVIDIA, naskah dibuat oleh Gemini. vLLM dan LiteLLM memakai penyedia yang dipilih. |
| `--voiceover-lang` | `en` | Pilih bahasa naskah, `en` untuk Inggris atau `id` untuk Indonesia. Pilih suara yang sesuai secara terpisah. |
| `--voiceover-voice` | `en-GB-MaisieNeural` | Tentukan ID suara `edge-tts`, misalnya `id-ID-ArdiNeural` untuk bahasa Indonesia. |
| `--voiceover-style` | `analysis` | Pilih gaya komentar dari `analysis`, `reaction`, `lesson`, `summary`. |
| `--voiceover-length` | `short` | Pilih `short` untuk sasaran durasi 5–15 detik, `normal` untuk 20–40 detik, atau `long` untuk 40–60 detik. |
| `--voiceover-volume` | `1.0` | Kalikan volume narasi dengan faktor ini. Nilai `1.0` mempertahankan volume narasi dan `0` membisukannya. |
| `--original-volume` | `0.15` | CLI menyimpan nilai volume audio sumber ini, tetapi [proses pencampuran narasi](../clipping/studio/core.py) saat ini belum menerapkannya. |

```bash
python main.py --url "VIDEO_URL" --voiceover --voiceover-lang id --voiceover-voice id-ID-ArdiNeural --voiceover-style reaction
```

## Watermark

| Opsi | Bawaan | Penggunaan |
|---|---|---|
| `--watermark` | Nonaktif | Aktifkan watermark. Sertakan `--text` atau `--image`. Jika keduanya diberikan, teks mendapat prioritas. |
| `--text` | — | Masukkan teks watermark. Apit nama yang mengandung spasi dengan tanda petik. |
| `--image` | — | Masukkan jalur berkas `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, atau `.tiff` yang sudah ada. PNG transparan cocok untuk logo. |
| `--opacity` | `70` | Atur opasitas dengan bilangan bulat dari 1 sampai 100 persen. Nilai `100` berarti sepenuhnya terlihat. |
| `--position` | `center-right` | Pilih posisi dari `top-left`, `top-center`, `top-right`, `center-left`, `center`, `center-right`, `bottom-left`, `bottom-center`, `bottom-right`. |
| `--padding` | `0` | Atur jarak dari tepi terdekat dalam piksel. Gunakan nol atau bilangan bulat positif. |
| `--watermark-font-size` | `0` | Atur ukuran teks dalam piksel. Nilai `0` memilih ukuran otomatis sekitar 3% dari tinggi bingkai. |
| `--watermark-scale` | `15` | Tentukan tinggi logo dengan bilangan bulat dari 1 sampai 100 persen tinggi bingkai. |

```bash
python main.py --url "VIDEO_URL" --watermark --text "Channel Name" --position bottom-right --opacity 70 --padding 24
```
