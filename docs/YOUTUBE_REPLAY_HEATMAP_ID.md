# Heatmap replay YouTube

[← README Indonesia](README_ID.md) · [English](YOUTUBE_REPLAY_HEATMAP.md) · **Bahasa Indonesia**

Saat Anda mengunduh video YouTube, OpenSource Clipping otomatis memakai heatmap replay jika tersedia. Bersama transkrip, AI menerima hingga delapan rentang waktu yang paling sering diputar ulang oleh penonton. Rentang berlabel **Most replayed** mendapat prioritas.

Skor tiap rentang menunjukkan seberapa sering penonton memutar ulang bagian tersebut dibandingkan bagian lain dalam video yang sama. AI menggunakan konteks percakapan untuk menentukan awal dan akhir klip. AI juga bisa memilih momen di luar rentang itu.

Fitur ini berlaku di semua mode tampilan, baik dengan subtitle YouTube maupun transkrip Whisper. Opsi `--no-subs` hanya menonaktifkan tampilan subtitle pada klip. AI tetap bisa memakai data replay.

Jika heatmap tidak tersedia atau tidak valid, AI hanya menggunakan transkrip. Hal yang sama berlaku untuk MP4 lokal, video yang digunakan kembali lewat `--reuse-source-video`, dan unduhan dari platform lain. Jika Anda memuat hasil AI dari cache, aplikasi melewati tahap pemilihan klip.

---

## Menonaktifkan heatmap replay

Agar AI memilih momen hanya dari transkrip, tambahkan `--no-replay-heatmap` pada perintah CLI.

```bash
python main.py --url "https://www.youtube.com/watch?v=xn62VNS-IsM" --no-replay-heatmap
```

| Antarmuka | Pengaturan |
|---|---|
| Web Studio | Matikan **Heatmap replay YouTube** saat membuat job. |
| Notebook | Atur `USE_REPLAY_HEATMAP = False`. |
| API Python | Berikan argumen `use_replay_heatmap=False` pada `ClipRequest`. |
