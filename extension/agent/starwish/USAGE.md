# Membuat klip dengan OpenSource Clipping di Starwish

Panduan untuk `opensource-clipping` 0.57.1, paket lengkap dengan Qwen. [Referensi teknis](README.md) · [Semua parameter](opensource-clipping/agent.yaml)

**Untuk satu highlight vertikal**, lampirkan satu MP4 berisi percakapan, tulis “Pilih satu momen terbaik”, lalu biarkan parameter kosong. Qwen membaca transkrip dan memilih satu bagian berdurasi 20–60 detik. Hasil standar berupa MP4 1080 × 1920 dengan audio sumber, subtitle jika tersedia, dan thumbnail JPEG. Anda tidak perlu menyiapkan Kaggle atau kunci API AI.

## Pilih cara membuat klip

| Tujuan | Yang dikirim | Parameter |
| --- | --- | --- |
| Minta satu highlight | MP4 berisi percakapan | Kosong atau `{}` |
| Minta tiga highlight podcast | MP4 berisi percakapan | [podcast.json](examples/podcast.json) |
| Potong satu adegan yang sudah diketahui | MP4 yang mencakup 03:12–03:52 | [manual.json](examples/manual.json) |
| Ganti tampilan klip sebelumnya | MP4 asli, `metadata.json` dan `transcript.json` | [reuse.json](examples/reuse.json) |

**Cara mengisi permintaan.** Tulis tujuan singkat di kolom permintaan. Agen membaca setelan dari `params`. Salin isi salah satu contoh JSON ke kolom parameter tanpa menambahkan pembungkus `{"params": …}`. Kirim video dan aset pendamping sebagai lampiran terpisah. Berkas contoh di tabel berisi pengaturan, sehingga tidak perlu dilampirkan sebagai aset.

### Tiga highlight podcast dari MP4

Lampirkan rekaman asli dan gunakan [pengaturan podcast](examples/podcast.json) berikut.

```json
{
  "clips": 3,
  "ratio": "9:16",
  "dynamic_split": true,
  "font_style": "HORMOZI",
  "subtitle_mode": "plain"
}
```

Qwen mengurutkan momen menurut peringkat dan menyaring bagian yang tumpang tindih. Saat satu wajah terdeteksi, wajah itu mengisi bingkai vertikal. Saat dua wajah atau lebih terdeteksi, dua wajah utama tampil di panel atas dan bawah. Subtitle HORMOZI tampil tanpa sorotan kata.

`clips` menerima angka 1–30, dengan nilai bawaan 1. Jumlah itu adalah target. Hasil bisa lebih sedikit jika momen yang cocok terbatas atau waktu dan ruang penyimpanan hampir habis. Durasi 20–60 detik berlaku untuk bagian sumber yang dipilih otomatis. Pembuka dan pemangkasan jeda dapat mengubah durasi akhir.

### Menggunakan tautan publik

Saat memilih klip YouTube secara otomatis, AI mempertimbangkan bagian yang sering diputar ulang bersama transkrip YouTube atau Whisper. Jika heatmap tidak tersedia, AI memakai transkrip saja. Tambahkan `"use_replay_heatmap": false` untuk mematikannya. Rentang manual dan hasil yang dipakai ulang tetap mengikuti waktu yang sudah ditentukan.

Ganti lampiran video utama dengan `url`. Contoh ini meminta satu highlight dari YouTube dengan pengaturan bawaan.

```json
{
  "url": "https://www.youtube.com/watch?v=D5MnF6tq8ao"
}
```

Anda juga bisa menambahkan `url` ke pengaturan podcast atau potongan manual. Gunakan satu tautan HTTPS ke video YouTube, file MP4 Google Drive yang bisa diunduh, video TikTok, atau Reel/postingan video tunggal Instagram. Hindari tautan folder dan playlist. Jika platform menolak akses, hapus `url` dan lampirkan MP4 yang Anda miliki.

Gunakan materi yang Anda berhak olah. Jangan sertakan cookie, kata sandi, kunci API, atau tautan berisi token pribadi. Pada paket standar, Qwen memproses transkrip di ruang kerja Starwish.

### Memotong adegan secara manual

Contoh [manual.json](examples/manual.json) menghasilkan satu klip 40 detik. Sesuaikan waktu dan judul thumbnail dengan rekaman Anda.

```json
{
  "ranges": [
    {"start": "03:12", "end": "03:52", "title": "Cerita dari ruang IGD"}
  ],
  "ratio": "9:16",
  "dynamic_split": true,
  "font_style": "HORMOZI",
  "subtitle_mode": "plain"
}
```

Isi `ranges` dengan 1–3 rentang sesuai urutan hasil yang diinginkan. Hitung waktu dari awal sumber. Anda bisa menulis `192` detik, `"03:12"` atau `"00:03:12.000"`. Pastikan akhir setiap rentang berada setelah awalnya dan masih di dalam video.

**Hilangkan `clips` saat memakai `ranges`.** Gunakan cara manual juga untuk video tanpa ucapan atau jika rentang waktu transkrip kurang dari 20 detik.

### Mengganti gaya tanpa memilih ulang adegan

Lampirkan **MP4 sumber asli** beserta `metadata.json` dan `transcript.json` dari satu pekerjaan yang sama. Jika sebelumnya memakai B-roll atau logo PNG, sertakan kembali aset yang dipakai dengan nama semula. Gunakan [reuse.json](examples/reuse.json) berikut untuk mempertahankan potongan dan mengganti gaya subtitle.

```json
{
  "reuse": true,
  "font_style": "CINEMATIC",
  "subtitle_mode": "plain"
}
```

Agen memakai pilihan adegan dan waktu kata tersimpan tanpa menjalankan ulang Qwen atau Whisper. Jangan sertakan `url`, `clips`, `ranges` atau pengaturan analisis. MP4 hasil render sudah dipotong sehingga waktunya tidak cocok sebagai sumber.

## Pengaturan yang sering dipakai

| Kebutuhan | Pengaturan |
| --- | --- |
| Rasio dan resolusi | `ratio` menerima `9:16` (bawaan), `16:9`, `1:1`, `4:5` atau `3:4`. `render_height` menentukan sisi pendek gambar dalam piksel, bawaan `1080`. Pilih `720` untuk render lebih ringan. |
| Subtitle | `subtitle_mode` menerima `karaoke` (bawaan), `plain` atau `off`. `off` menyembunyikan teks di video. SRT tetap tersedia jika ada teks. |
| Tampilan teks | `font_style` memakai `CLASSIC` secara bawaan. Pilihan lain meliputi `HORMOZI` dan `CINEMATIC`. `words_per_sub` membatasi 1–15 kata per entri, bawaan 5, jika ada waktu per kata. |
| Sumber teks | Agen memakai subtitle YouTube jika tersedia. Jika tidak ada, Whisper menyalin ucapan dari audio. Gunakan `"subtitle_source": "whisper"` untuk meminta transkripsi langsung. |
| Kamera | `dynamic_split` dan `face_tracking` hanya untuk `9:16`. Keduanya mati secara bawaan. Untuk gameplay, biarkan keduanya mati. |
| Musik | Musik mati secara bawaan. Kombinasikan `"bgm_mode": "ducking"` dan `"bgm_volume_percent": 20` agar musik merendah saat ada dialog. |

Untuk menyisipkan footage pendamping, lampirkan MP4 kedua dan tambahkan `"broll": {"file": "monitor-igd.mp4", "duration": 4}`. Sesuaikan nama berkas dengan lampiran. Video sisipan tampil selama empat detik di tengah klip, sementara audio dan subtitle utama terus berjalan.

Lihat juga [Hook V2](README.md#cuplikan-pembuka), [watermark](README.md#watermark-teks-atau-logo-png), [kamera podcast](README.md#pelacakan-wajah-untuk-podcast) dan [kualitas ekspor](README.md#kualitas-ekspor).

## Memeriksa hasil

| Berkas | Yang perlu diperiksa |
| --- | --- |
| `clip.mp4` dan `thumbnail.jpg` | Putar klip pertama dengan suara dan periksa judul pada thumbnail. Klip kedua dan ketiga memakai akhiran `_2` dan `_3`. |
| `clip.srt`, `clip_2.srt`, `clip_3.srt` | Waktu dihitung dari awal MP4 masing-masing. Jika teks sudah terlihat di video, matikan subtitle tambahan di pemutar agar tidak tampil dua kali. |
| `clips_extra.zip` | Bila ada lebih dari tiga hasil, ekstrak arsip ini untuk mendapatkan klip keempat dan seterusnya beserta thumbnail dan SRT yang tersedia. |
| `metadata.json` | Bandingkan `requested_clips` dan `returned_clips`. Jika jumlahnya kurang, lihat `shortfall_reason`. Untuk pilihan otomatis, cek waktu di sumber, judul dan alasan setiap pilihan. |
| `transcript.json` | Transkrip dengan waktu sumber. Simpan bersama metadata untuk render ulang. |
| `metadata_preview.json` | Draf YouTube dan TikTok jika diaktifkan. Aktif secara bawaan untuk pilihan otomatis. Agen tidak mengunggah klip ke media sosial. |

## Contoh melalui CLI Starwish

Setelah agen tersedia di marketplace, periksa identitas dan harga lewat `starwish show opensource-clipping`. Jika Anda setuju dengan biaya yang ditampilkan, jalankan contoh berikut dari folder yang berisi `podcast.mp4` dan [podcast.json](examples/podcast.json). Perintah `hire` mengirim pekerjaan berbayar.

```sh
starwish hire opensource-clipping "Pilih tiga highlight podcast" --file podcast.mp4 --params "@podcast.json"
```

Untuk render ulang, ulangi opsi `--file` untuk setiap lampiran dan gunakan `--params "@reuse.json"`. Untuk contoh tautan publik, simpan objek JSON berisi `url` sebagai berkas parameter dan hilangkan `--file podcast.mp4`.
