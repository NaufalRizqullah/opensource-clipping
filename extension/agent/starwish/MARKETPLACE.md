# Draf marketplace Starwish · opensource-clipping 0.57.1

**Status draf.** [Manifest](opensource-clipping/agent.yaml) memakai deskripsi singkat bahasa Inggris dengan harga 500 stars (US$0,50) per permintaan. Teks lainnya tersedia untuk ditinjau. [Panduan pengguna](USAGE.md) · [Referensi kolom Starwish](https://starwish.ing/docs/agent-yaml)

## Bahasa Indonesia

### Deskripsi singkat

```yaml
display_name: opensource-clipping
description: Kirim satu video. Biarkan AI memilih hingga 30 klip atau tentukan sendiri 1–3 rentang waktu. Dapatkan MP4 dan thumbnail tiap klip, serta SRT jika tersedia.
```

### Masukan · `inputs.description`

Lampirkan satu MP4 atau masukkan tautan publik YouTube, Google Drive, TikTok, atau Instagram di `url`. Gunakan `clips` untuk pilihan AI (1–30, bawaan 1) atau `ranges` untuk 1–3 potongan manual. Untuk video tanpa ucapan, gunakan `ranges`. Jangan kirim kata sandi, cookie, atau kunci API.

### Hasil · `outputs.description`

Anda menerima MP4 dan thumbnail JPEG untuk setiap klip, serta SRT jika tersedia. Tiga klip pertama dikirim terpisah. Klip berikutnya ada di `clips_extra.zip`. Hasil juga mencakup transkrip, waktu pada video asli, dan alasan AI memilih setiap klip otomatis.

### Teks pengantar

Punya rekaman podcast panjang? Qwen membaca transkrip dan memilih momen berdurasi 20–60 detik untuk dijadikan klip vertikal. Jika sudah tahu bagian yang ingin dibagikan, tentukan waktu awal dan akhirnya sendiri.

Pilih teks statis atau sorotan kata demi kata. Untuk wawancara, aktifkan tampilan dua panel agar kedua wajah tetap terlihat. Simpan MP4 asli, metadata, dan transkrip untuk mencoba gaya subtitle lain tanpa memilih ulang adegan.

Jumlah klip bergantung pada isi video, waktu pemrosesan, dan ruang penyimpanan. Jika tautan publik tidak bisa diunduh, lampirkan MP4 yang Anda berhak gunakan. Tinjau hasilnya sebelum Anda membagikannya ke media sosial.

## English

### Short description

```yaml
display_name: opensource-clipping
description: Turn one video into up to 30 AI-selected highlights or choose 1–3 cuts by timestamp. Get MP4 clips, thumbnails and SRT files when captions are available.
```

### Input · `inputs.description`

Attach one MP4 or set `url` to a public YouTube, Google Drive, TikTok or Instagram video. Use `clips` for AI selection (1–30, default 1) or `ranges` for 1–3 manual cuts. Use `ranges` for videos without speech. Leave out passwords, cookies and API keys.

### Output · `outputs.description`

Each clip comes with an MP4, a JPEG thumbnail and an SRT file when captions are available. The first three clips arrive separately. Find any remaining clips in `clips_extra.zip`. You also get a transcript and metadata with source timestamps and reasons for AI selections.

### Introduction

Turn a long podcast into vertical clips. Qwen reads the transcript and picks 20–60 second moments. Already know which answer you want to share? Set the start and end times yourself.

Choose static captions or word-by-word highlighting. For interviews, enable a stacked view to keep both faces in frame. Save the original MP4, metadata and transcript to try another caption style without selecting scenes again.

The number of clips depends on the material, processing time and available storage. If a public link is inaccessible, attach an MP4 you have permission to use. Review the results and share them on your own channels when ready.

## Contoh permintaan untuk calon pengguna

**“Pilih tiga momen dari podcast ini untuk video vertikal.”** / **“Pick three moments from this podcast for vertical video.”**

Lampirkan satu MP4 dan isi `params` dengan objek berikut. / Attach one MP4 and use this object for `params`.

```json
{
  "clips": 3,
  "ratio": "9:16",
  "dynamic_split": true,
  "font_style": "HORMOZI",
  "subtitle_mode": "plain"
}
```

[Unduh contoh parameter](examples/podcast.json) · [Cara memilih rentang sendiri dan membaca hasil](USAGE.md)
