# Rencana implementasi editor klip web offline di Docker

**Status usulan · 29 Desember 2026 · Acuan `808358c`**

**Audit 30 Desember 2026** · [Hasil pengujian tahap 1–5, perbaikan dan batas verifikasi](../web-editor-offline.md#audit-integrasi-tahap-1-sampai-5).

**Target** · Dashboard React di `web/dashboard` dan FastAPI di `web/api` melalui Docker. Kotak di bawah merekam rencana awal. Untuk paket yang sudah diuji, lihat [panduan editor web dan hasil verifikasi](../web-editor-offline.md). Contoh tag image di dokumen rencana ini merujuk versi pertama.

Setelah sebuah klip selesai, pengguna memilih **Edit** di kartu hasil, memperbaiki satu kata sambil memutar video, lalu memilih **Ekspor versi baru**. Video asli, klip lain, hasil analisis dan transkrip sumber tetap utuh. Dengan aset tersedia di mesin, operasi ini harus berhasil setelah restart Docker tanpa internet, GPU, token, Whisper atau layanan LLM.

[Keputusan dasar](#keputusan-dasar) · [Data dan API](#data-dan-api) · [1. Subtitle](#tahap-1--subtitle-dan-revisi) · [2. Potongan](#tahap-2--potongan-dan-transkrip) · [3. Framing](#tahap-3--framing-dan-gaming-split) · [4. Komposisi](#tahap-4--hook-b-roll-musik-dan-audio) · [Docker](#paket-docker-offline) · [Uji rilis](#uji-rilis)

## Keputusan dasar

### Batas perubahan

- **Web yang dituju** menggunakan [Compose](../../docker-compose.yml), [Vite](../../web/dashboard/vite.config.js), [BrowserRouter](../../web/dashboard/src/main.jsx) dan [`web.api.app:app`](../../web/api/app.py). Tambahkan halaman `/job/:jobId/clip/:clipId/edit` dan API di origin yang sama. Pertahankan halaman pembuatan job, SSE generasi, pengaturan dan unduhan lama.
- **Studio GitHub tetap terpisah.** Jangan mengubah `docs/studio/`, `docs/index.html`, `web/studio/`, GitHub Pages, notebook, CLI, extension, atau `web/api/managed/`. Jangan menambahkan layanan, dependensi npm, route, atau flag ke kanal tersebut.
- [`clipping/studio/`](../../clipping/studio/core.py) adalah kode Python yang juga dipanggil oleh web. Gunakan fungsi murni yang sudah ada. Untuk menangkap data saat render, pasang objek internal opsional pada konfigurasi tepercaya worker web. Tanpa objek itu, alur, nama file, kontrak `ClippingEngine`, manifest, pembersihan dan biaya render kanal lain harus tetap sama. Jangan menaruh callback di payload HTTP.
- **Prioritas pengiriman** adalah subtitle → potongan → framing → komposisi. Siapkan penyimpanan dan paket Docker dalam tahap 1. Setiap tahap wajib mempunyai satu skenario kerja lokal dari UI sampai file ekspor. Fitur yang belum tersedia ditentukan oleh kemampuan backend dan aset klip.

### Kebutuhan offline per alur

| Alur | Bahan lokal minimal | Perilaku jika bahan kurang |
| --- | --- | --- |
| Koreksi subtitle dan ekspor | Master tanpa subtitle aplikasi, kata bertiming atau cue manual, font, FFmpeg dengan libass | Sediakan unduh asli dan alasan spesifik. Jika master ada tetapi teks kosong, izinkan menambah cue manual. |
| Potong dalam master | Master dan peta waktu hasil | Boleh memangkas MP4 lama sebagai salinan dengan peringatan bahwa teks yang sudah menyatu ikut terpotong. |
| Perluas potongan atau ubah crop | Sumber lokal, daftar bagian, aset terkait. Untuk crop manual cukup CPU. | Tawarkan pilihan untuk menghubungkan ulang sumber yang cocok. Jangan mengambil URL lama secara otomatis. |
| Gaming Split, hook, B-roll, BGM dan audio | Sumber, koordinat manual atau hasil deteksi tersimpan, file media lokal dan audio terpisah sesuai edit | Nonaktifkan hanya operasi yang membutuhkan bahan yang hilang. Master yang telah dicampur tetap bisa dipakai untuk subtitle. |
| Buat klip dari unggahan tanpa AI | Jalur manual web yang diusulkan di tahap 1, video lokal, rentang awal–akhir dan cue yang diketik atau diimpor | Tetap bisa dipakai pada instalasi baru dengan volume kosong dan tanpa model. |
| Buat highlight otomatis dari awal | Upload lokal, model transkripsi lokal, vLLM lokal jika analisis baru diperlukan dan model tambahan sesuai mode | Jika belum lengkap, tampilkan komponen yang kurang dan pilihan manual. Jangan beralih ke provider cloud. |

**Mengedit hasil dan menghasilkan highlight otomatis memiliki prasyarat berbeda.** [Runner](../../clipping/runner.py) membuat transkrip sebelum membaca `gemini_response.json`. Tombol Bypass AI belum menjamin bebas transkripsi. Simpan bahan editor pada saat generasi pertama, lalu panggil renderer satu klip yang tidak masuk kembali ke tahapan download, transkripsi dan pemilihan highlight.

### Titik integrasi yang perlu dijaga

| Kondisi repo saat ini | Pekerjaan implementasi |
| --- | --- |
| [JobDetail](../../web/dashboard/src/pages/JobDetail.jsx) menampilkan video, skor, durasi, peringkat dan Download. [Worker](../../web/api/worker.py) menyusun hasil dari video yang diverifikasi mesin. | Tampilkan Edit hanya pada klip yang berkasnya valid, termasuk sukses parsial pada job gagal atau dibatalkan. Gunakan ID klip stabil sebagai key React. |
| [Reuse](../../web/api/routes/jobs.py) dapat menggunakan ID job lama. [Store](../../web/api/store.py) menyimpan `outputs/jobs.json` dan mengosongkan daftar klip saat reuse. | Beri tiap eksekusi ID generasi baru. Lindungi salinan asli dan tautan ke generasi lama. Jangan memakai Clone & Rerun untuk menyimpan edit. |
| [Engine](../../clipping/engine.py) menyusun `data_segmen` dari Whisper atau JSON3. [Subtitle core](../../clipping/subtitle_core.py) dapat mengestimasi waktu yang kosong. | Simpan transkrip sekali per sumber sebelum diringkas atau dikelompokkan ulang. Bawa asal dan ketelitian timestamp dari parser. |
| [Renderer](../../clipping/studio/core.py) membakar subtitle pada cabang hook, segmen, utama dan narasi. File kerja ASS dan video sementara umumnya dibersihkan. | Bentuk master **dengan audio** yang bebas teks aplikasi. Menyalin `m_silent` atau menyimpan ASS saja tidak mencukupi. |
| [Konfigurasi](../../web/api/config_adapter.py) menunjuk ke upload atau `outputs/{job_id}/video_asli.mp4`. [Route file](../../web/api/routes/files.py) melayani berkas langsung di folder output job. | Resolusi sumber melalui server. Simpan transkrip, draf, ekspor dan master di volume privat terpisah. Jangan meletakkannya di root output publik. |
| [Worker](../../web/api/worker.py) membatasi render ke satu slot karena state dan file sementara bersama. | Generasi, proxy berat dan ekspor memakai satu penjadwal. Pisahkan status, pembatalan dan ID tugas. Hindari antrean paralel kedua yang berebut renderer. |
| [Pencatatan penggunaan LLM](../../clipping/usage.py) terhubung ke runner untuk tahap generasi dan kandidat. | Ekspor lokal tidak boleh mencatat kandidat baru, menimpa `llm_usage.json` atau menambah biaya inferensi. Pisahkan metrik waktu render editor dari pemakaian AI. |

### Pilihan pustaka

Pakai kontrol React khusus editor dan elemen `<video>` sebagai penentu waktu. [JASSUB](https://github.com/ThaUnknown/jassub) menggambar ASS pada canvas. [WaveSurfer.js](https://wavesurfer.xyz/docs/) dengan Regions menambahkan waveform di tahap 2. FFmpeg native di backend menangani video dan audio. Tidak perlu membawa encoder FFmpeg ke browser atau menambah server Remotion.

Pola [ClipEditor OpenShorts](https://github.com/mutonby/openshorts/blob/7bfd522bfd1747208381e92361fd714d7fd606b8/dashboard/src/components/ClipEditor.jsx) yang diambil ialah dua monitor, transkrip yang bisa diklik, undo dan perbedaan antara draf dengan render terakhir. Adaptasi pemetaan [recut](https://github.com/mutonby/openshorts/blob/7bfd522bfd1747208381e92361fd714d7fd606b8/recut.py) untuk hook dan trim proyek ini. Saat satu kata berubah, pertahankan waktu kata lain. Hindari pembagian ulang durasi seluruh teks seperti pada [editor teks referensi](https://github.com/mutonby/openshorts/blob/7bfd522bfd1747208381e92361fd714d7fd606b8/dashboard/src/components/SubtitleModal.jsx#L201-L220).

## Data dan API

### Struktur implementasi yang diusulkan

| Lokasi baru | Tanggung jawab |
| --- | --- |
| `web/dashboard/src/pages/ClipEditor.jsx` dan `src/editor/` di dashboard | Route, reducer, riwayat lokal, pintasan, monitor, inspector, panel subtitle, timeline, framing, audio dan dialog ekspor. Muat secara lazy saat Edit dibuka. |
| `web/dashboard/src/editor/api.js` | Klien relatif ke `/api`, pembatalan request usang, versi draf, unggah aset, polling ekspor dan penanganan konflik. Ikuti [pola klien](../../web/dashboard/src/api.js). |
| `web/api/routes/editor.py` dan `web/api/editor/models.py` | Endpoint FastAPI, model Pydantic dengan field eksplisit, batas ukuran, ID aman, kapabilitas dan kode kesalahan. |
| `web/api/editor/{store,assets,capture}.py` | SQLite lokal untuk indeks dan revisi, impor media, kepemilikan berkas, snapshot generasi, pencatatan bagian yang benar-benar dirender. |
| `web/api/editor/{timeline,captions,render}.py` | Transformasi waktu, kompilasi ASS, pemilihan jalur render, pemeriksaan hasil. Frame pratinjau dan ekspor memakai keputusan yang sama. |
| `web/api/editor/{tasks,offline,check_ready}.py` | Siklus tugas editor, aturan sumber lokal, pemeriksaan kesiapan. Gunakan slot eksekusi bersama dari worker. |
| `tests/editor/`, `web/dashboard/tests/editor/`, `tests/e2e/editor/` | Uji data dan API, komponen React, pengujian browser dan Docker dengan media sintetis. |

### Penyimpanan dan identitas

Gunakan SQLite bawaan Python pada volume lokal `OSC_EDITOR_ROOT`. Pertahankan `jobs.json` untuk halaman job yang ada. Simpan hanya referensi editor ringan pada respons klip melalui tambahan opsional di [ClipDetail](../../web/api/models.py). Jangan mengirim transkrip sumber, URL internal, kredensial atau seluruh konfigurasi ke kartu hasil.

```text
/var/lib/osc/editor/
  editor.sqlite3
  sources/<source_id>/source.ext
  sources/<source_id>/words.json
  sources/<source_id>/proxy.mp4
  sources/<source_id>/peaks.json
  clips/<clip_id>/original.mp4
  clips/<clip_id>/masters/<master_id>.mp4
  clips/<clip_id>/versions/<revision_id>/recipe.json
  clips/<clip_id>/versions/<revision_id>/captions.ass
  clips/<clip_id>/exports/<export_id>.mp4
  assets/<asset_id>/media.ext
  work/<task_id>/
```

- `generations` mengikat `job_id` ke `generation_id` baru setiap eksekusi. `clips` menyimpan `clip_id`, generasi, rank tampilan, ID master awal, ekspor aktif dan status bahan. Buat ID acak di server. Jangan merujuk klip dengan indeks array atau rank saja.
- `sources` dan `assets` mencatat jenis, ukuran, fingerprint isi, durasi, codec, dimensi setelah rotasi, sample rate, versi dan jumlah referensi. Simpan satu salinan sumber per konten bila perlu. Hard link hanya untuk aset yang dijamin immutable dan berada pada filesystem sama. Lindungi dari overwrite reuse dengan salinan privat untuk setiap file yang dapat ditulis ulang.
- `drafts` menyimpan dokumen terkini dan penghitung versi. `revisions` menyimpan snapshot immutable setiap ekspor dan `parent_revision_id`. `tasks` menyimpan status, progres, permintaan pembatalan, kode kegagalan dan kunci idempotensi. Arsipkan data terstruktur tanpa token, cookie dan path host.
- SQLite menjadi acuan draf, revisi dan daftar media yang sah. `recipe.json` adalah salinan snapshot untuk mereproduksi hasil. Gunakan versi skema, migrasi transaksional, backup sebelum migrasi dan tes membuka versi lama. Jangan menyalin database aktif tanpa mekanisme backup konsisten.
- Simpan `original.mp4` tanpa modifikasi. Setiap ekspor membaca master atau sumber. Ekspor yang sudah memiliki subtitle tidak pernah menjadi master baru. Saat framing atau komposisi berubah, hasilkan master baru dan ikat ke revisi. Revisi terdahulu tetap dapat dipulihkan.
- Perkirakan ukuran setiap salinan dari durasi dalam detik × bitrate dalam bit per detik / 8. Satu menit pada 6 Mb/s memerlukan sekitar 45 MB. Tambahkan ruang untuk sumber, berkas sementara dan ekspor. Periksa ruang bebas sebelum antre dan sebelum encode. Jika bahan editor gagal disimpan saat generasi biasa, tetap kirim klip yang sah dengan alasan `editor_unavailable`. Bersihkan proxy dan file kerja tak terpakai lebih dahulu. Hapus bahan permanen hanya melalui aksi eksplisit setelah memeriksa referensi dan tugas aktif.

### Bentuk draf dan pemetaan waktu

Contoh parsial berikut mewakili dua bagian dari satu sumber. Angka frame adalah posisi pada hasil yang sudah dinormalisasi ke 30 fps. Waktu sumber memakai mikrodetik sejak awal media, dengan PTS dan timebase asli disimpan di indeks media.

```json
{
  "schema_version": 1,
  "clip_id": "clp_17",
  "draft_version": 8,
  "base_revision_id": "rev_0",
  "master_id": "mst_0",
  "output": {"width": 1080, "height": 1920, "fps": 30, "audio_hz": 48000},
  "parts": [
    {"id": "p1", "kind": "main", "source_id": "src_4", "in_us": 10000000, "out_us": 12000000, "first_frame": 0, "stop_frame": 60},
    {"id": "p2", "kind": "main", "source_id": "src_4", "in_us": 14000000, "out_us": 16000000, "first_frame": 60, "stop_frame": 120}
  ],
  "captions": {
    "enabled": true, "preset": "HORMOZI", "karaoke": true,
    "words_per_group": 5, "position": {"mode": "layout"},
    "edits": [{"part_id": "p2", "word_id": "w42", "text": "koreksi"}]
  },
  "layout": {"mode": "standard", "ratio": "9:16"},
  "overlays": [],
  "audio": {"mode": "keep_mix"}
}
```

1. Bentuk daftar keputusan potong atau EDL sesuai urutan keluaran. Jenis bagian mencakup `hook`, `transition`, `voiceover` dan `main`. Simpan bagian tanpa dialog juga. Hook V2 dapat mengulang rentang sumber. Narasi memiliki audio dan waktu sendiri.
2. Semua rentang berbentuk `[awal, akhir)`. Bangun batas frame dan sampel secara kumulatif di server, jangan percaya nilai turunan dari browser. Validasi sumber VFR menggunakan timestamp hasil decode. Gunakan detik desimal hanya pada batas pemanggilan helper lama. Bulatkan ke satuan ASS sekali saat serialisasi.
3. Iris setiap kata dengan rentang bagian, pindahkan ke waktu lokal bagian, lalu tambahkan offset frame pada hasil. Beri identitas kemunculan `(part_id, word_id)`. Kata yang hilang setelah potong tidak dirender. Simpan koreksi yang kehilangan pasangan untuk ditinjau saat undo. Jangan menggandakan satu kata pada sambungan dua bagian kontigu.
4. Pada contoh di atas, kata di 14,50 detik sumber berada di 2,50 detik hasil. Jika ditambah intro 45 frame, kata itu tampil di 4,00 detik. Klik kata di program harus bisa kembali ke 14,50 detik sumber. Saat kursor berada di transisi buatan, monitor sumber menandai bahwa tidak ada frame sumber.
5. Durasi kartu lama berasal dari batas utama. Gunakan frame hasil terverifikasi dan ffprobe untuk durasi editor. Simpan waktu sumber dan waktu program dengan label berbeda. Tulis pengujian bolak-balik di batas potongan, audio dan transisi.

### Kontrak API web

Daftarkan router hanya saat `OSC_WEB_EDITOR=1`. Prefix klip adalah `/api/jobs/{job_id}/clips/{clip_id}`. Semua endpoint berikut merupakan usulan. Nama route tanpa awalan `/api` dalam tabel mengikuti prefix klip.

| Operasi | Perilaku dan respons |
| --- | --- |
| `GET /api/editor/ready` | Kembalikan kesiapan editor dasar, status offline, versi paket, font dan daftar kemampuan opsional beserta alasannya. Pisahkan dari `/api/ready` untuk generasi AI. |
| `POST /api/editor/imports` | Terima ID unggahan milik instalasi, waktu awal dan akhir serta cue opsional. Buat job manual dan klip awal melalui antrean lokal. Kembalikan 202 dan ID job. |
| `GET /api/jobs/{job_id}/generations` | Daftar generasi dan ID klip yang diarsipkan. Sediakan akses riwayat saat hasil terbaru memakai ulang ID job yang sama. |
| `GET /editor` | Berikan revisi aktif, draf, nomor versi, URL media relatif, bagian, ukuran, preset lokal dan kemampuan aktual seperti `can_reframe`. |
| `POST /prepare` dan `POST /relink` | Siapkan master job lama atau hubungkan ulang upload setelah fingerprint diperiksa. Bila data lama tidak memiliki fingerprint, minta pratinjau kecocokan dan buat revisi terpisah tanpa mengganti referensi asli. |
| `GET /transcript?clock=source&from_ms=…&to_ms=…` | Kata per jendela untuk sumber atau program, ID, asal waktu dan status estimasi. Batasi ukuran respons dan dukung cursor. |
| `GET /media/{asset_id}` dan `GET /peaks` | Media inline dengan HTTP Range, MIME benar dan dukungan seek. Puncak waveform per tingkat zoom baru ditambahkan di tahap 2. |
| `POST /preview-ass` dan `POST /preview-frame` | Validasi perubahan lokal, kembalikan ASS beserta versi permintaan atau satu frame berteks untuk browser tanpa JASSUB. Tidak membuat revisi. |
| `PUT /draft` | Terima versi dasar dan perintah edit bertipe. Terapkan dalam transaksi bila versi cocok. Kembalikan draf ternormalisasi dan nomor versi baru. |
| `POST /previews` | Tahap 2–4. Buat pratinjau resolusi rendah untuk rentang yang berubah, terikat versi draf dan fingerprint input. |
| `POST /assets` | Tahap 4. Unggah B-roll atau audio lokal, periksa isi dan durasi, kembalikan ID aset privat. |
| `POST /exports` | Terima versi draf, format dan kunci idempotensi. Bekukan snapshot, masukkan ke antrean dan balas 202 berisi ID tugas. Klik ganda tidak boleh membuat dua ekspor. |
| `GET /tasks/{id}` dan `POST /tasks/{id}/cancel` | Polling progres dan tahap aktif, batalkan hanya tugas terkait. Hentikan polling ketika terminal. Jangan memakai status job generasi untuk ekspor. |
| `GET /versions`, `POST /versions/{id}/restore` | Daftar asli dan hasil, waktu, revisi induk serta tautan unduh. Restore menyalin keputusan ke draf baru. File lama tetap utuh. |

**Validasi dan akses**

- Cocokkan job, generasi, klip dan kepemilikan aset pada setiap operasi. Mount editor privat tidak boleh menjadi static directory. Jangan menerima path, URL media eksternal, opsi shell, filter FFmpeg atau tag ASS mentah dari draf. Gunakan argumen subprocess terpisah, escape teks ASS dan render teks UI sebagai teks biasa.
- Validasi ukuran unggahan, durasi dan jumlah bagian di backend. Tolak angka tak hingga, NaN, rentang terbalik, sumber di luar batas, MIME palsu, path traversal dan symlink yang keluar dari root. Gunakan 404 untuk aset tidak dikenal, 409 untuk konflik, 416 untuk Range tidak valid, 422 untuk data edit tidak valid, 503 untuk kemampuan tidak siap dan 507 untuk ruang kurang.
- Ikat deployment pribadi ke loopback. Untuk deploy bersama, wajib ada autentikasi, otorisasi per pemilik job, pemeriksaan origin dan proteksi CSRF sesuai mekanisme sesi, termasuk pada route output lama. Jangan menganggap ID acak sebagai izin akses. Jangan mencatat isi transkrip, token atau path lokal di log pengguna.

**Siklus tugas dan revisi**

1. Autosave menyerialkan satu penulisan per draf. Tab lain yang menerima 409 bisa memuat versi terbaru atau menyimpan salinan. Undo dan redo memperbarui draf, bukan berkas media.
2. Tugas mengikuti `queued → running → verifying → succeeded`. Jalur lain berakhir sebagai `failed`, `cancelled` atau `interrupted`. Simpan hasil sementara di `work/<task_id>`. Pembatalan menunggu proses anak berhenti, melepaskan slot dan membersihkan hanya file milik tugas itu.
3. Validasi ukuran, stream, dimensi, durasi, audio dan kemampuan decode. Publikasikan file dengan rename atomik pada volume sama lalu commit indeks. Jika crash di antaranya, rekonsiliasi file tanpa indeks saat startup. Jangan tandai sukses jika file tidak dapat diputar.
4. Jika pengguna mengedit lagi selama ekspor, hasil lama masuk riwayat tanpa menimpa draf baru. Perbarui ekspor aktif hanya jika versi masih cocok. Saat restart, tandai tugas yang terputus dan tawarkan retry dari snapshot. Cegah reuse atau hapus job saat ada penulisan aktif.
5. Jalankan satu proses Uvicorn untuk antrean ini. Satukan semaphore generasi dan ekspor. Gunakan operasi pratinjau ASS ringan di luar antrean video, dengan batas ukuran dan pembatalan. Gabungkan permintaan proxy berulang agar satu slider tidak mengantrekan puluhan render.

## Tahap 1 — Subtitle dan revisi

**Hasil yang harus terlihat** · Pengguna membuka Edit dari kartu hasil, mencari kata yang salah, memperbaikinya sambil video dijeda, melihat sorotan baru, menyimpan draf dan mengunduh MP4 revisi pertama.

### 1A. Siapkan jalur lokal dan bahan editor

- [ ] Tambahkan flag, direktori privat, migrasi indeks, pemeriksaan kesiapan dan image offline pada [bagian Docker](#paket-docker-offline). Pastikan startup dasar berjalan tanpa kunci cloud atau model.
- [ ] Tambahkan pilihan **Buka video lokal** di [NewJob](../../web/dashboard/src/pages/NewJob.jsx). Pakai upload yang sudah ada, validasi lewat ffprobe dan pilih seluruh durasi atau satu rentang. Simpan sebagai job manual di store web tanpa memanggil `_run_pipeline_sync`. Sediakan cue manual atau impor SRT UTF-8 dengan validasi waktu. Jangan menampilkan estimasi waktu per kata sebagai hasil Whisper.
- [ ] Pertahankan `filename` pada respons upload lama dan tambahkan ID unggahan yang dipetakan server ke file terverifikasi. Bedakan asal `local` di respons job manual dari enum provider URL di `JobCreateRequest`. Isi progres dan hasil klip job manual agar polling JobDetail tetap bekerja. Pada job manual ganti Clone & Rerun dengan **Buka sumber lokal** supaya pengguna tidak diarahkan ke validasi provider AI.
- [ ] Untuk job generasi biasa, pasang penangkap data di worker melalui [config override](../../clipping/service.py). Ambil `data_segmen` setelah transkripsi sukses dan sebelum analisis. Simpan ID kata stabil, bahasa bila tersedia, waktu asal, kelompok serta status estimasi. Jika gagal sebelum menghasilkan klip, bersihkan referensi yatim.
- [ ] Catat setiap bagian saat jalur render nyata dipilih, termasuk Hook V1, Hook V2, glitch atau flash, narasi yang tersedia, smart trim, B-roll yang benar-benar muncul, BGM yang benar-benar dipilih, hasil deteksi dan konfigurasi layout. Jangan merekonstruksi semuanya hanya dari `start_time` dan `end_time`.
- [ ] Pada jalur editable, hasilkan master bersuara tanpa teks aplikasi dengan memisahkan pembentukan gambar dan audio dari burn subtitle. Tangani semua titik burn termasuk `vo_subs`. Susun ASS hasil dari waktu tiap bagian sebelum menghasilkan MP4 awal. Pertahankan pemilihan thumbnail serta efek yang ada. Uji perbedaan akibat urutan sharpen, glow, subtitle dan encode. Bila mode tertentu belum setara, pertahankan keluaran lama dan tandai kemampuan terbatas untuk mode tersebut.
- [ ] Jika `no_subs` aktif, simpan kata bila ada dan mulai dari layer tersembunyi. Gunakan ulang berkas awal yang benar-benar bersih bila aman. Hanya aktifkan tombol Edit setelah artefak diverifikasi. Dukung job parsial dengan membaca klip sukses dari hasil worker.
- [ ] Untuk job lama, cek master, sumber dan metadata saat dibuka. Tawarkan **Siapkan bahan edit** bila dapat dibentuk ulang secara lokal. Jika hanya MP4 dengan teks permanen yang tersisa, beri label **Teks menyatu dengan video**. Sediakan putar dan unduh. Hindari menimpakan subtitle kedua secara otomatis.

### 1B. Buat pratinjau dan panel subtitle

- [ ] Tambahkan tombol pada [JobDetail](../../web/dashboard/src/pages/JobDetail.jsx), route di [App.jsx](../../web/dashboard/src/App.jsx) serta panel berisi video hasil, daftar cue, input per kata, pemutar, timeline sederhana, undo/redo, indikator draf dan riwayat. Pada layar sempit letakkan video di atas tab. Pertahankan posisi putar saat pengguna mengubah satu kata.
- [ ] Gunakan [generator ASS](../../clipping/studio/subtitles.py), [aturan karaoke](../../clipping/subtitle_core.py), [tipografi](../../clipping/typography_core.py) dan [dimensi](../../clipping/render_layout_core.py). Pisahkan fungsi murni dari import ML bila diperlukan. Satu dokumen ASS yang sudah divalidasi digunakan oleh pratinjau dan ekspor revisi yang sama. Font dan PlayRes mengikuti ukuran hasil.
- [ ] Dukung preset `DEFAULT`, `STORYTELLER`, `HORMOZI`, `CINEMATIC`, kelompok 1–15 kata, aktif/nonaktif, karaoke, warna teks/sorotan, ukuran, outline dan posisi. Warna, ukuran dan posisi bebas memerlukan override baru pada pembuat ASS karena sebagian nilai sekarang tetap. Pertahankan `typography_plan` dan pemisahan gaya hook bila tersedia.
- [ ] Koreksi ejaan mempertahankan waktu lama. Pecah kata hanya di dalam rentang kata itu. Gabung memakai awal kata pertama dan akhir kata terakhir. Tandai waktu estimasi untuk inspeksi. Menghapus teks tidak memotong video. Pertahankan tanda baca, baris baru, Unicode dan karakter khusus tanpa menyisipkan perintah ASS.
- [ ] Gabungkan ketikan beruntun sekitar 150–250 ms sebelum meminta ASS, abaikan respons usang dan ganti track JASSUB tanpa memuat ulang video. Perbarui frame saat jeda. Lepaskan worker, canvas, object URL dan listener ketika berpindah klip, termasuk saat React StrictMode memasang ulang komponen.
- [ ] Bila browser tidak mendukung worker atau OffscreenCanvas, sediakan pratinjau frame lokal dengan label yang jelas. Autosave setelah jeda sekitar 750 ms, flush saat ekspor, beri peringatan jika navigasi akan meninggalkan perubahan yang belum disimpan.

### 1C. Ekspor dan kriteria selesai

- [ ] Render hanya klip terpilih dari master dan ASS. Gunakan audio asli bila kompatibel, selain itu encode AAC satu kali. Gunakan H.264, `yuv420p` dan faststart untuk MP4 pada profil CPU. Saat teks dinonaktifkan, hindari encode video tambahan jika stream sudah sesuai.
- [ ] Tampilkan progres, pembatalan, retry, **Unduh asli**, **Unduh versi ini** dan **Pulihkan ke draf**. Periksa fingerprint klip asli serta klip tetangga sebelum dan sesudah dua ekspor.
- [ ] Uji satu kata, teks kosong, ratusan edit berturut-turut, restart saat ada draf, dua tab, MP4 tanpa audio, hook beserta trim dan posisi Gaming Split. Verifikasi melalui UI bahwa tidak ada teks ganda, kata lain tidak bergeser dan nol panggilan transkripsi, analisis maupun jaringan eksternal.

## Tahap 2 — Potongan dan transkrip

**Prasyarat** · Master, ID kemunculan kata dan peta waktu tahap 1 telah lulus uji. **Hasil** · Pengguna bisa menyusun ulang klip sambil melihat konteks ucapan dan mendengar sambungan sebelum ekspor.

### 2A. Monitor dan waveform

- [ ] Tampilkan **Sumber** dan **Hasil** berdampingan, dengan toggle satu monitor pada layar kecil. Tampilkan label waktu yang sedang dipakai. Gunakan satu pemutar audio aktif agar tidak ada gema. Draf baru menandai hasil lama sebagai **Belum diperbarui** sampai proxy revisi yang tepat diterima.
- [ ] Gunakan sumber langsung jika browser bisa membukanya. Buat proxy H.264/AAC dengan keyframe rapat hanya bila dibutuhkan. Catat durasi, orientasi, ukuran, dan hubungan proxy ke PTS asli. Proxy untuk navigasi saja. Render akhir selalu membaca aset resolusi asli.
- [ ] Hitung puncak minimum dan maksimum audio bertingkat di worker, simpan berdasarkan fingerprint sumber dan resolusi waktu. Gunakan WaveSurfer Regions bersama elemen video yang ada, ambil hanya jendela yang terlihat. Sumber tanpa audio tetap mendapat penggaris waktu dan handle trim.
- [ ] Buat daftar transkrip virtual untuk sumber panjang, pencarian kata, scroll mengikuti playhead, sorotan kata aktif dan klik untuk seek. Bedakan **perbaiki teks**, **hapus subtitle** dan **buang bagian video**. Jika transkrip tidak tersedia, gunakan frame dan waveform.

### 2B. Keputusan potong dan render

- [ ] Implementasikan In/Out, geser kedua batas, split, buang, tambah dari sumber, duplikat dan susun ulang bagian. Sediakan snap ke kata dengan tombol untuk mematikannya. Dukung Space, I, O, undo/redo dan langkah satu frame saat fokus di luar input teks.
- [ ] Terapkan perubahan pada EDL draf tanpa menulis ulang transkrip sumber. Tampilkan durasi bersih dan total termasuk intro. Buat salinan ID kemunculan saat duplikasi. Tinjau ulang overlay dan cue yang keluar dari rentang setelah perubahan.
- [ ] Gunakan [trim_core](../../clipping/trim_core.py) untuk rentang monoton dan retiming jeda. `studio_spans` melewati satu segmen, jadi ubah batas utama langsung untuk trim tunggal. Jangan meneruskan susunan mundur atau duplikat ke `segment_frames`. Kompilasi setiap kemunculan secara independen lalu concat sesuai urutan pengguna.
- [ ] Untuk **Silence Trim**, tampilkan gap yang benar-benar dibuang beserta durasi semula. Izinkan memulihkan gap bila media asal tersedia. Jangan mengulang pemilihan AI atau menganggap semua area tanpa subtitle adalah hening.
- [ ] Buat proxy program pada perubahan struktur saat pengguna melepas handle. Abaikan respons dengan versi lebih lama, gabungkan permintaan dan batalkan tugas usang. Pratinjau pendek di sekitar sambungan harus mencakup suara kedua sisinya.

| Keputusan | Input dan algoritma |
| --- | --- |
| Hanya kata atau gaya berubah | Master yang sesuai → regenerasi ASS → burn saat ekspor. |
| Pangkas bagian di dalam master dan pertahankan seluruh gambar serta mix | Konversi batas ke waktu master. Trim gambar dan audio dengan durasi sama, concat, retime kata, buat master turunan lalu burn. Pastikan potong presisi di luar keyframe. |
| Pulihkan jeda, ambil ucapan baru atau ubah urutan yang membuat musik/overlay perlu disusun ulang | Bangun ulang bagian dari sumber dan aset terpisah. Validasi ketersediaan sebelum mengantre. |
| Framing, layout atau komposisi berubah | Buat master baru dari sumber dan resep revisi. Jangan meng-crop dari master yang sudah membuang area gambar yang diminta. |

**Uji selesai** · Pangkas satu segmen, buang jeda, susun B–A–B, perpanjang ke luar klip, coba sumber yang hilang dan batalkan render. Verifikasi susunan frame, kata pada setiap kemunculan, durasi audio, urutan undo dan hasil setelah reload. Periksa penggunaan memori dengan sampel sumber panjang dan perilaku saat proxy belum siap.

## Tahap 3 — Framing dan Gaming Split

**Implementasi web · editor-v3** — [Panduan Bingkai](../web-editor-offline.md#tahap-3--bingkai-dan-gaming-split) dan [tes media](../../tests/test_web_framing.py). Renderer CPU web memakai geometri bersama `gaming_split.plan`, `render_layout_core.dimensions` dan filter FFmpeg untuk frame, proxy serta ekspor. Profil opsional `docker-compose.vision.yml` mengunci satu kotak hasil deteksi OpenCV per pilihan. Split screen dan camera switch yang sudah dirender tetap tersedia melalui bingkai asli. Rekonstruksi B-roll terpisah mengikuti tahap 4.

**Prasyarat** · Jalur rekonstruksi dari sumber tahap 2 tersedia. **Hasil** · Pengguna bisa mengganti rasio dan komposisi kamera secara manual pada CPU serta memakai deteksi lokal jika asetnya siap.

### 3A. Koordinat dan tata letak

- [ ] Tambahkan tab **Bingkai** dengan rasio 9:16, 16:9, 1:1, 3:4 dan 4:5 dari [model web](../../web/api/models.py). Ikuti `render_height`, termasuk mode sumber bila tersedia. Gunakan [dimensions](../../clipping/render_layout_core.py) untuk ukuran output genap. Sediakan crop tengah, crop manual, reset otomatis, terapkan ke bagian ini atau semua bagian yang sesuai.
- [ ] Tampilkan kotak crop di monitor sumber. Lepaskan offset letterbox, perhitungkan rotasi dan skala proxy sebelum mengubah koordinat pointer ke piksel sumber. Simpan persegi final beserta dimensi sumber. Gunakan server untuk validasi batas, aspect ratio dan ukuran minimal. Uji round-trip setelah resize.
- [ ] Gunakan kembali [render hybrid](../../clipping/studio/render_hybrid.py) untuk mode yang didukung. Tambahkan jalur crop manual yang melewati pemanggilan detektor. Kunci lintasan atau hasil deteksi yang dipakai agar koreksi teks dan rerender yang sama tidak memindahkan subjek.
- [ ] Pertahankan mode [split screen](../../clipping/studio/render_split_screen.py) dan [camera switch](../../clipping/studio/render_camera_switch.py) bila resep, deteksi atau diarization lokal tersedia. Flag sudah ada di backend. Jangan menjanjikan kontrol baru untuk kombinasi yang belum didukung dan jangan memicu unduhan saat mengganti mode.

### 3B. Gaming Split

- [ ] Bagikan kontrol yang sekarang ada di NewJob. Mode ini hanya 9:16, tanpa split screen biasa atau camera switch. Validasi [aturan layout](../../clipping/contracts.py), ROI `auto` atau `x:y:width:height`, `0 < top_ratio < 1`, `auto_facecam_height` dan `game_crop` 1:1 atau 3:4.
- [ ] Gunakan [gaming_split.plan](../../clipping/gaming_split.py) untuk menghitung kamera, gameplay, target kamera dan tinggi panel genap. Pisahkan permintaan pengguna dari ROI hasil deteksi. Simpan apakah ROI semula otomatis karena `fit_camera` dapat berubah saat ROI dianggap manual.
- [ ] Saat hasil otomatis tidak meyakinkan atau model tidak tersedia, tawarkan ROI manual dan crop tengah 9:16 dengan penjelasan. Jika `plan.top == 0`, pakai posisi subtitle normal. Jika ada dua panel, gunakan `plan.top` aktual sebagai `gaming_split_y` untuk hook dan isi utama. Posisi kustom tetap dapat direset ke batas panel.
- [ ] Preview frame lokal setelah drag harus memakai transformasi yang sama dengan ekspor. Setelah mengganti rasio, hitung ulang safe area, baris subtitle, ukuran font, area gameplay, thumbnail dan overlay. Jangan menggeser waktu atau mengacak audio.

**Uji selesai** · Uji lima rasio, sumber vertikal dan landscape, ROI manual di tepi, nilai di luar batas, ROI auto tersimpan, tinggi otomatis, kedua crop gameplay, tanpa webcam, konflik mode dan pergantian rasio setelah trim. Bandingkan koordinat hasil server dengan frame ekspor, termasuk saat berulang di hook. Jalur CPU manual tetap berfungsi saat direktori model kosong.

## Tahap 4 — Hook, B-roll, musik dan audio

**Implementasi web · editor-v4** — [Panduan Komposisi](../web-editor-offline.md#tahap-4--komposisi), [tes media](../../tests/test_web_composition.py) dan [tes browser](../../web/dashboard/tests/editor.spec.js). API menyimpan aset per klip di volume editor. [Susunan](../../web/api/editor/arrange.py) memakai jam program 30 fps dan [mixer](../../web/api/editor/mix.py) merender pratinjau serta ekspor dengan FFmpeg lokal. Transisi memakai generator lokal dan aturan frame dari `hook_core`. Posisi sisipan mengikuti `broll_core.Placement` dengan dukungan urutan ulang. Profil offline cukup memakai CPU tanpa model. Koleksi MP3 dipasang secara baca-saja dan bersifat opsional.

**Prasyarat** · Simpan bahan terpisah dan keputusan aktual sejak tahap 1. **Hasil** · Pengguna dapat mengganti susunan pembuka, footage sisipan dan campuran suara dalam satu revisi tanpa memanggil API eksternal.

### 4A. Pembuka

- [ ] Pisahkan **teks pembuka** dari **cuplikan pembuka**. Teks pembuka merupakan layer baru yang memiliki isi, gaya, posisi dan durasi sendiri. Gunakan layer ASS terpisah dengan batas aman terhadap subtitle. Jangan mengganti judul metadata atau teks thumbnail secara diam-diam.
- [ ] Sediakan mode tanpa pembuka, Hook V1 dengan rentang sumber dan durasi 1–10 detik, atau Hook V2 berisi 2–6 cuplikan. Saat mengimpor job, ikuti prioritas Hook V2 yang sekarang independen dari flag V1. Pertahankan hasil fallback aktual saat item sumber tidak lengkap.
- [ ] Gunakan [hook_core](../../clipping/hook_core.py) dan [v2_helpers](../../clipping/studio/v2_helpers.py) untuk urutan, jumlah frame dan transisi. Hitung flash sesudah setiap cuplikan termasuk yang terakhir. Untuk V1 gunakan media lokal atau langsung gunakan generator lavfi di [effects](../../clipping/studio/effects.py). Setel URL kosong sebelum mencoba render offline.
- [ ] Susun ulang offset hook, transisi, narasi dan isi utama. Tawarkan **hubungkan koreksi teks ke semua kemunculan** hanya sebagai aksi eksplisit. Saat hook diubah atau dimatikan, kata dan overlay isi utama harus mengikuti awal yang baru.

### 4B. B-roll dan lapisan visual

- [ ] Tangkap salinan B-roll yang benar-benar digunakan saat generasi sebelum file sementara dibersihkan. Simpan ID media, rentang sumber dan rentang tayang. Kata kunci Pexels saja tidak cukup untuk mengulang hasil secara offline.
- [ ] Sediakan pustaka lokal dan upload pengganti. Tambahkan drag, geser, trim, hapus, urutkan dan mute audio sisipan secara default. Tampilkan status aset hilang dan minta pilihan mengganti atau menghapus layer. Jangan mengunduh ulang dari internet.
- [ ] Gunakan [broll_core](../../clipping/broll_core.py) dan [segment_broll](../../clipping/studio/broll.py) agar seek, fade dan zoom berlanjut pada segmen aktif. Bedakan overlay yang menempel ke ucapan dari overlay yang tetap pada waktu program. Simpan aturan itu saat memindahkan segmen.
- [ ] Definisikan urutan komposisi yang deterministik untuk gambar utama, layout kamera, B-roll, efek, teks pembuka dan subtitle. Validasi kembali lewat sampel visual karena urutan efek generasi lama bisa berbeda. Cegah dua kali penerapan efek yang sudah menyatu di master.

### 4C. Musik, suara asli dan narasi

- [ ] Tampilkan trek suara sumber, BGM dan narasi bila tersedia. Sediakan volume, mute, fade awal/akhir, titik mulai musik, pemilihan lagu dan dua mode `background` atau `ducking`. Pakai [helper BGM](../../clipping/studio/audio_bgm.py) dan [koleksi lokal](../../assets/bgm/README.md). Simpan lagu aktual dari pemilihan acak pertama, termasuk fallback ke chill bila terjadi. Acak ulang hanya atas aksi pengguna.
- [ ] Simpan referensi audio sumber sebelum mixing dan bahan narasi. Jangan menambahkan musik kedua ke master yang sudah bercampur. Jika hanya mix final yang ada, izinkan menjaga mix atau mengatur volume keseluruhan, lalu nonaktifkan kontrol stem yang tidak tersedia.
- [ ] Gunakan [voiceover_core](../../clipping/voiceover_core.py) untuk durasi dan sampel narasi. Web dapat mempertahankan, menonaktifkan atau mengganti suara dari file lokal. Pembuatan suara melalui layanan daring berada di luar jalur offline. Saat narasi berubah, perbarui cue khusus narasi tanpa mengubah transkrip sumber.
- [ ] Render campuran pada 48 kHz, jaga batas durasi video, hindari clipping audio dan sediakan preview pendek melalui filter yang sama dengan ekspor. Pada 30 fps, satu frame memuat 1.600 sampel per kanal. Ukur sinkronisasi pada awal, semua sambungan dan bagian akhir.

**Uji selesai** · Susun Hook V2, ubah urutannya, ganti transisi, letakkan B-roll melewati gap, ganti lagu, uji ducking dan hilangkan narasi. Ulangi ekspor setelah restart tanpa internet. Sumber, waktu, lagu dan posisi harus tetap sama. Uji pula audio kosong, narasi lebih panjang, aset hilang serta kegagalan sementara.

## Tahap 5 — Paket Docker offline dan uji rilis

**Implementasi web · editor-v5** — Tahap ini menggabungkan distribusi Docker dan pemeriksaan rilis setelah komposisi. Lihat [panduan instalasi dan pemulihan](../web-editor-offline.md#instalasi-dari-paket-editor-v5), [pembuatan paket](../../scripts/package-editor.mjs), [alat PowerShell](../../scripts/editor-offline.ps1) dan [tes rilis](../../tests/editor/test_offline_release.py). Contoh versi pertama di bawah tetap menjadi catatan rancangan awal.

### Paket Docker offline

- [x] Paket CPU dan profil deteksi lokal dengan manifest, checksum, pemberitahuan lisensi serta startup tanpa build atau pull.
- [x] Status offline, pemeriksaan font dan model, fallback manual dan mode pustaka baca saja.
- [x] Backup empat volume saat berhenti, verifikasi cadangan dan pemulihan ke proyek baru dengan perlindungan volume lama.
- [x] Pengujian integrasi browser, pemulihan draf serta ekspor ulang sesudah restart. Batas lingkungan uji dicatat pada panduan rilis.

**Definisi lulus** · Sesudah persiapan image, mesin tujuan hanya memerlukan Docker Engine, Compose, paket image yang sesuai arsitektur CPU, berkas Compose dan video lokal. Saat membuka dashboard untuk pertama kali di browser dengan cache kosong, tidak boleh ada instalasi paket, pull image, akses CDN, unduhan model, permintaan kunci atau panggilan cloud. Offline di sini berarti browser tetap terhubung ke server Docker lokal.

### Build dan dependensi

- [ ] Pertahankan [Compose dev](../../docker-compose.yml) untuk pengembangan. Buat `docker-compose.offline.yml` mandiri tanpa merge otomatis dengan dev. Jangan mount checkout ke `/app` pada produksi karena dapat menutupi isi image dan membawa konfigurasi host. Lihat [perilaku bind mount](https://docs.docker.com/engine/storage/bind-mounts/).
- [ ] Tambahkan target `offline` pada [Dockerfile backend](../../Dockerfile) dan [Dockerfile dashboard](../../web/dashboard/Dockerfile). Pertahankan target default lama. Gunakan base image dan dependensi terkunci, hindari upgrade yt-dlp tanpa versi pada target offline. Buat `package-lock.json` di dashboard dan pakai `npm ci` saat build. Jangan memasang paket dari entrypoint.
- [ ] Backend tetap `web.api.app:app` dengan satu worker non-root. Sertakan FFmpeg, ffprobe, libass, fontconfig, filter audio dan encoder CPU H.264/AAC. Siapkan izin tulis untuk volume serta cache font sebelum mengganti user. Jangan memasukkan `.env`, cookie, cache pribadi, kunci atau media pengguna ke image. Perketat kedua build context termasuk [.dockerignore](../../.dockerignore).
- [ ] Sajikan `vite build` secara statis melalui reverse proxy non-root di port 8080. Teruskan `/api/` hanya ke `backend:8000`. SPA fallback ke `index.html` hanya untuk navigasi halaman. Pastikan 404 API dan aset tetap 404. Jangan buffer SSE. Teruskan Range, Content-Range dan status 206/416. Sesuaikan batas upload dengan batas berkas 2 GiB di API ditambah overhead multipart. Layani WASM sebagai `application/wasm` dan worker JS dengan MIME yang benar.
- [ ] Hilangkan Google Fonts dari [index.html](../../web/dashboard/index.html). Paketkan Inter UI dan kedua wajah font tiap preset sesuai [DAFTAR_FONT](../../clipping/config.py), termasuk font thumbnail. Simpan bawaan di `/opt/osc/assets` di luar mount font kustom. Sediakan katalog font yang sama untuk JASSUB dan FFmpeg melalui ID serta fingerprint. Set `queryFonts: false`, pakai worker dan WASM normal maupun SIMD dari origin sendiri. Audit lisensi berkas font, FFmpeg dan [komponen paket JASSUB](https://github.com/ThaUnknown/jassub/blob/master/package.json) sebelum distribusi.
- [ ] Rilis pertama memakai CPU. Jalur GPU merupakan opsi tambahan yang harus lulus uji yang sama. Kegagalan probe GPU tidak boleh memblokir editor.

**Hasil eksperimen sebelum implementasi** · Uji terisolasi Windows dengan Vite 6.4.6, JASSUB 2.5.41, WaveSurfer.js 8.1.7 dan Chromium 145 berhasil memuat MP4 dari server lokal di dev dan build. Worker default build gagal pada IIFE, sementara di dev terjadi 404 worker dan kemudian masalah ekspor CommonJS bila hanya JASSUB yang dikecualikan. Gunakan titik awal berikut di [vite.config.js](../../web/dashboard/vite.config.js) dengan tetap mempertahankan plugin React dan proxy. Uji ulang di Linux container setelah lockfile tersedia.

```js
worker: { format: 'es' },
optimizeDeps: {
  exclude: ['jassub'],
  include: ['jassub > throughput'],
},
```

Lihat [format worker Vite 6](https://v6.vite.dev/config/worker-options) dan [optimasi dependensi bersarang](https://v6.vite.dev/config/dep-optimization-options). Pada sampel sintetis 360 × 640, batas bawah piksel terang berbeda satu piksel antara pratinjau dan hasil FFmpeg untuk teks yang dikoreksi dan batas Gaming Split. Angka ini hanya hasil sampel. Uji ulang seluruh preset pada font produksi.

### Kebijakan sumber dan model

Terapkan `OSC_OFFLINE=1` di backend sebelum memilih provider, mengantre atau membuka sumber. Antarmuka menerima kebijakan yang sama dari endpoint kemampuan. Matikan kontrol URL dan provider eksternal di NewJob dan Settings untuk mode ini. Jika klien lama meminta fungsi daring, balas kesalahan yang menjelaskan kebutuhan aset tanpa mengirim permintaan keluar.

| Jalur yang perlu diaudit | Perlakuan offline |
| --- | --- |
| [Download dan Whisper](../../clipping/engine.py), [runner](../../clipping/runner.py), replay dan JSON3 | Input hanya upload terverifikasi atau sumber lokal yang tersimpan. Jangan memanggil yt-dlp, fallback unduhan subtitle atau heatmap. Bila pengguna memilih transkripsi, load Faster-Whisper dari direktori model yang lengkap. Gunakan CPU int8 pada profil CPU yang didukung. Jangan memakai nama model yang menyebabkan unduhan. |
| [Konfigurasi AI](../../web/api/config_adapter.py) | Jalur editor dan impor manual tidak memanggil validasi provider generasi. Untuk analisis baru, izinkan vLLM lokal terkonfigurasi operator pada jaringan `media` dengan model yang sudah tersedia. Jangan menggunakan default host gateway, API key cloud atau fallback Gemini, NVIDIA dan LiteLLM jarak jauh. |
| [Deteksi](../../clipping/studio/face_detection.py) dan [diarization](../../clipping/diarization.py) | Paket tambahan untuk MediaPipe/YOLO lokal. Dukung hasil deteksi tersimpan dan ROI manual. Pyannote saat ini memerlukan token dan memuat model lewat nama. Tanpa jalur model lokal lengkap yang sudah diverifikasi, nonaktifkan diarization baru. Jangan menunggu percobaan unduhan gagal. |
| [Tipografi](../../clipping/studio/typography.py), thumbnail, efek dan Pexels | Gunakan file font dan thumbnail lokal, generator transisi lokal dan pustaka B-roll milik pengguna. Blokir fungsi pengunduh sebelum dipanggil, termasuk pada fallback. |
| Narasi, musik dan dependensi opsional | Pakai audio lokal. Jangan memanggil Edge TTS, layanan suara, telemetri, pemeriksaan pembaruan atau registri model. Pastikan MP3 bawaan memang tersedia dan diperbolehkan untuk paket distribusi. |
| Cache dan kegagalan | Gunakan [HF_HUB_OFFLINE](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables#hfhuboffline) untuk Hub. Flag ini tidak memblokir klien HTTP lain. Tambahkan kebijakan aplikasi dan pemisahan jaringan. Jika aset wajib hilang, beri kode spesifik dan opsi perbaikan lokal. |

Sediakan paket model opsional terpisah dengan manifest versi, ukuran dan checksum. Mount read-only ke lokasi yang dinyatakan di konfigurasi operator. Server vLLM lokal merupakan layanan tambahan beserta image dan bobotnya sendiri. Paket inti tetap harus lolos seluruh skenario manual tanpa layanan itu.

### Contoh Compose usulan

Blok ini adalah spesifikasi untuk file baru. Image, endpoint, pemeriksa kesiapan dan flag editor belum diimplementasikan. Saat membuat rilis, ganti tag contoh dengan tag versi yang identik di mesin build dan mesin tujuan.

```yaml
services:
  backend:
    image: osc-backend:editor-v1
    pull_policy: never
    environment:
      OSC_WEB_EDITOR: "1"
      OSC_OFFLINE: "1"
      OSC_EDITOR_ROOT: /var/lib/osc/editor
      OSC_ASSETS_DIR: /opt/osc/assets
      HF_HUB_OFFLINE: "1"
      MAX_CONCURRENT_JOBS: "1"
    volumes:
      - uploads:/app/uploads
      - outputs:/app/outputs
      - editor:/var/lib/osc/editor
      - fonts:/app/custom_fonts
    networks: [media]
    healthcheck:
      test: ["CMD", "python", "-m", "web.api.editor.check_ready"]
      interval: 15s
      timeout: 5s
      retries: 10
      start_period: 30s
  frontend:
    image: osc-dashboard:editor-v1
    pull_policy: never
    ports: ["127.0.0.1:5173:8080"]
    networks: [edge, media]
    depends_on:
      backend:
        condition: service_healthy
networks:
  media:
    internal: true
  edge: {}
volumes:
  uploads: {}
  outputs: {}
  editor: {}
  fonts: {}
```

Backend hanya bergabung ke [jaringan internal Compose](https://docs.docker.com/reference/compose-file/networks/#internal). Frontend menerbitkan port [loopback](https://docs.docker.com/engine/network/port-publishing/) dan menghubungkan browser ke API. Jaringan `edge` sendiri masih memungkinkan koneksi keluar. Gunakan firewall atau lingkungan uji terisolasi untuk menutup akses internet frontend dan browser sambil mempertahankan localhost serta DNS internal Docker. Uji bahwa tidak ada **percobaan** akses eksternal, termasuk permintaan gagal. Jangan memakai `network_mode: none` untuk pasangan layanan yang perlu saling berkomunikasi.

`web.api.editor.check_ready` direncanakan sebagai pemeriksa ringan HTTP ke `127.0.0.1:8000/api/editor/ready` dengan timeout. Saat startup, verifikasi SQLite, hak tulis, font, ffprobe dan render ASS singkat menggunakan libass. Cache hasil tes berat. Gagalkan healthcheck hanya bila fungsi dasar tidak dapat berjalan. Jika satu preset atau model opsional hilang, laporkan kemampuan yang dinonaktifkan dan tetap buka dashboard. Saat flag editor mati, gunakan `/api/health` dan sembunyikan tab editor. [Readiness generasi](../../web/api/readiness.py) juga mengecek impor ML, sehingga kegagalannya tidak otomatis berarti editor subtitle gagal.

### Urutan distribusi yang harus didukung

Perintah berikut menjadi tes penerimaan **sesudah target dan file usulan dibuat**. Persiapan dilakukan dengan koneksi internet pada platform yang sesuai. Uji mode dev terpisah agar Compose asli tidak ikut berubah.

```sh
docker build --target offline -t osc-backend:editor-v1 .
docker build --target offline -t osc-dashboard:editor-v1 ./web/dashboard
docker compose -f docker-compose.offline.yml config --quiet
docker image save --output osc-editor-v1.tar osc-backend:editor-v1 osc-dashboard:editor-v1
```

Kirim arsip, berkas Compose, daftar checksum dan pemberitahuan lisensi. Arsip image tidak berisi volume pengguna. Untuk membawa pekerjaan lama, sediakan backup dan restore terpisah atas uploads, outputs, editor dan font dengan indeks yang konsisten. Jangan menimpa volume yang sudah ada.

Pada mesin tujuan, putus internet, verifikasi checksum, kemudian jalankan dari direktori paket.

```sh
docker image load --input osc-editor-v1.tar
docker compose -p osc-local -f docker-compose.offline.yml up -d --no-build --pull never --wait
docker compose -p osc-local -f docker-compose.offline.yml ps
```

Buka [dashboard lokal](http://127.0.0.1:5173). Pastikan halaman Edit bisa dimuat langsung setelah refresh. Periksa `/api/editor/ready` melalui proxy, lakukan satu ekspor, ubah draf lagi, lalu buat ulang container untuk memeriksa volume.

```sh
docker compose -p osc-local -f docker-compose.offline.yml up -d --force-recreate --no-build --pull never --wait
```

Pertahankan nama proyek Compose agar volume tetap sama. Jangan memakai `down -v` dalam prosedur restart atau upgrade. Lihat dokumentasi Docker untuk [save](https://docs.docker.com/reference/cli/docker/image/save/), [load](https://docs.docker.com/reference/cli/docker/image/load/) dan [up tanpa pull atau build](https://docs.docker.com/reference/cli/docker/compose/up/).

## Uji rilis

### Urutan pekerjaan yang dapat ditinjau terpisah

| Paket kerja | Bergantung pada | Hasil yang harus bisa diperiksa |
| --- | --- | --- |
| 1.1 · Kerangka web dan image | Dashboard dan API saat ini | Flag mati mempertahankan perilaku lama. Flag aktif menampilkan kemampuan lokal. Dashboard statis bisa dimuat tanpa Google Fonts. |
| 1.2 · Penyimpanan dan pengambilan bahan | 1.1 | Satu job menghasilkan ID generasi, transkrip privat, master bersuara dan peta waktu. Impor manual bisa menghasilkan bahan serupa pada CPU. |
| 1.3 · Editor subtitle | 1.2 | Satu kata berubah tanpa menggeser waktu kata lain. Draf bisa dimuat setelah refresh dan konflik dua tab ditangani. |
| 1.4 · Ekspor dan pemulihan | 1.2–1.3 | Dua versi MP4 berhasil dibuat tanpa mengubah asli. Uji instalasi offline bersih, pembatalan dan restart lulus sebelum tahap berikutnya. |
| 2.1 · Monitor dan waveform | 1.4 | Seek dua arah, HTTP Range, transkrip berjendela, penggunaan proxy dan dukungan media tanpa audio. |
| 2.2 · Penyusunan potongan | 2.1 | Trim tunggal, multi-segmen, gap, duplikasi, perubahan urutan dan subtitle yang tersinkron. |
| 3.1 · Framing standar | 2.2 | Transformasi koordinat dan render dari sumber pada lima rasio. |
| 3.2 · Gaming Split | 3.1 | ROI manual dan tersimpan, fallback, tinggi aktual, validasi kombinasi kamera dan posisi subtitle. |
| 4.1 · Hook dan overlay | 3.2 | V1, V2, transisi lokal, teks pembuka dan B-roll tersusun menurut peta waktu. |
| 4.2 · Audio dan finalisasi | 4.1 | Pilihan musik konsisten, mixing, ducking, narasi lokal serta uji gabungan keempat tahap pada image final. |

### Data uji dan hasil terukur

Simpan resep pembuatan media sintetis kecil di `tests/editor/fixtures/`. Buat file saat pengujian dengan FFmpeg lokal, tanpa mengunduh video dan tanpa memasukkan media pribadi ke git. Gunakan gambar dengan penanda posisi, counter frame, tone singkat pada batas diketahui, transkrip tetap dan font yang tersedia dalam paket.

| Kasus | Tindakan | Syarat lulus |
| --- | --- | --- |
| A · Instalasi bersih | Host tanpa internet, cache browser kosong, tanpa API key dan model. Impor video lokal, tambahkan cue, ekspor dua kali. | Halaman dan worker termuat dari localhost. MP4 terbuka, asli identik dan revisi dapat diunduh lagi setelah recreate. |
| B · Generasi biasa | Gunakan fixture job dua klip dengan transkrip. Koreksi satu kata lalu sembunyikan teks pada versi kedua. | Waktu kata lain identik. Teks lama tidak tampak. Tidak ada panggilan provider, perubahan klip kedua, skor atau analisis. |
| C · Pemetaan waktu | Gunakan contoh 10–12 dan 14–16 detik dengan intro 45 frame. Uji ulang B–A–B. | Kata 14,50 muncul di 4,00 detik sesuai contoh. Setiap kemunculan bisa diedit mandiri. Tidak ada subtitle yang melompati transisi. |
| D · Media beragam | Video VFR, rotasi 90°, MKV atau WebM melalui proxy, sumber tanpa audio, audio mono dan stereo. | Seek, waktu, orientasi dan crop sesuai gambar asli. UI tidak crash saat waveform tidak tersedia. |
| E · Caption dan layout | Semua preset, ukuran hasil, kelima rasio, Gaming Split dengan panel nyata dan tanpa webcam. Uji kata panjang, aksen, tanda kurung dan backslash. | Sorotan dan posisi sesuai. Tidak ada teks terpotong atau tag tak diinginkan. Hasil tanpa teks dibandingkan langsung dengan master. |
| F · Komposisi | Ulangi ekspor dengan V1, V2, cuplikan berulang, transisi, B-roll melintasi potongan dan musik ducking. | Aset dan urutan yang dipilih sama setelah restart. Tidak ada layer ganda, audio hilang, bunyi terputus atau drift kumulatif. |
| G · Race dan pemulihan | Klik ekspor dua kali, ubah draf saat render, batalkan antrean, hentikan proses saat encode atau setelah rename, lalu jalankan kembali. | Satu tugas untuk kunci sama, hasil aktif konsisten, tidak ada MP4 parsial terpublikasi atau tugas running permanen. |
| H · Penyimpanan dan akses | Simulasikan disk penuh, aset hilang, ID lintas job, path tidak sah, filter mentah, Range invalid, reuse dan penghapusan saat sibuk. | Ada alasan yang bisa ditindaklanjuti. Draf dan versi sah tetap dapat dibuka. Tidak ada data editor bocor melalui daftar output lama. |
| I · Aset offline | Hilangkan satu font, model, musik atau sumber dari fixture terisolasi. Coba pakai URL saat offline. | Preflight menunjukkan bahan yang hilang. Fitur mandiri lain tetap bekerja. Tidak ada retry menuju internet. |
| J · Kanal lain | Matikan editor dan jalankan suite kompatibilitas lintas kanal. Bandingkan manifest, artefak dan hasil pembatalan. | CLI, SDK, notebook dan Studio GitHub tidak membutuhkan volume editor atau dependensi browser. Tidak ada perubahan format laporan penggunaan LLM. |

**Toleransi awal untuk pengujian** · Pada timeline 30 fps, target deviasi batas kata dan titik potong maksimal satu frame terhadap EDL. Bandingkan durasi stream hasil decode dan sinkronisasi tone pada awal, tengah dan akhir setelah memperhitungkan delay codec. Catat kegagalan yang melebihi satu frame. Bandingkan posisi subtitle pada resolusi sama dengan toleransi awal dua piksel untuk font yang sama, lalu inspeksi manual untuk wrapping dan fallback glyph. Jangan memakai kesamaan biner MP4 sebagai syarat lintas encoder. Pakai checksum untuk membuktikan file asli tidak berubah.

Catat waktu buka editor, durasi pembuatan proxy, latensi pratinjau setelah debounce, waktu ekspor, puncak RAM dan tambahan penyimpanan pada CPU referensi. Bandingkan dengan render biasa pada klip yang sama. Ulangi pada video sumber panjang dan catat jumlah frame yang terlewat. Tetapkan anggaran kinerja dari hasil pengukuran sebelum mengaktifkan default untuk semua job.

### Verifikasi otomatis dan manual

- [ ] Backend memakai pytest untuk transformasi waktu, snapshot ASS, validasi, isolasi direktori, antrean dan restore. Jalankan juga tes yang sudah ada di repo berikut ini.

```sh
python -m pytest -q tests/test_worker.py tests/test_api_startup.py tests/test_runner_compatibility.py tests/test_channel_equivalence.py tests/test_usage_analytics.py tests/test_vllm_web.py
python -m pytest -q tests/test_trim_core.py tests/test_subtitle_core.py tests/test_typography_core.py tests/test_gaming_split.py tests/test_hook_core.py tests/test_broll_core.py tests/test_voiceover_core.py
```

- [ ] Tambahkan tes baru di `tests/editor/`, lalu jalankan `python -m pytest -q tests/editor`. Pasang pengganti provider yang langsung menggagalkan tes apabila ekspor editor memanggil LLM, Whisper, yt-dlp, unduhan model, Pexels atau layanan TTS.
- [ ] Tambahkan skrip `test:editor` dan `test:editor:e2e` pada [package.json](../../web/dashboard/package.json) untuk reducer, StrictMode, keyboard, seek, konflik, preview dan ekspor. Di CI build, jalankan dari `web/dashboard` dengan lockfile, lalu `npm run build`. Siapkan browser dan dependensi uji sebelum memutus internet.
- [ ] Jalankan E2E terhadap URL port 5173 pada image produksi, bukan hanya server dev. Uji Chromium dan minimal satu browser tambahan, jalur SIMD dan fallback, termasuk worker yang gagal dimulai. Tunggu ekspor selesai, buka MP4, periksa dengan ffprobe, dan ambil frame sebelum, tepat pada dan sesudah batas cue.
- [ ] Uji host kedua atau VM baru yang tidak memiliki source tree dan cache package manager. Jalankan prosedur distribusi di atas dengan image lokal. Catat permintaan dari halaman, worker, proxy dan backend. Izinkan hanya origin dashboard, DNS internal dan layanan yang disetujui. Kegagalan permintaan ke internet juga dihitung sebagai kegagalan uji offline.
- [ ] Ulangi setelah container dibuat ulang dengan volume lama. Uji terpisah menggunakan job lama hasil migrasi, proyek baru pada volume kosong, dan paket opsional dengan model lokal. Sukses paket model tidak boleh menyembunyikan ketergantungan tak sengaja pada mode dasar.

### Peluncuran dan rollback

1. Mulai dengan `OSC_WEB_EDITOR=0` pada konfigurasi biasa, lalu aktifkan pada instalasi Docker uji. Tampilkan tab berdasarkan kemampuan server. Validasi setiap tahap sebelum mengaktifkan tab berikutnya.
2. Sebelum migrasi, hentikan penulisan baru, selesaikan atau batalkan tugas aktif, ambil backup konsisten volume dan versi image. Verifikasi bahwa restore bisa dilakukan ke volume uji. Jangan memigrasikan semua video lama secara otomatis.
3. Bila editor bermasalah, hentikan antrean edit dan matikan `OSC_WEB_EDITOR`. Pertahankan `OSC_OFFLINE=1` serta aturan jaringan. Healthcheck harus memiliki mode saat editor mati yang memakai liveness API, sehingga dashboard lama tetap dapat dijalankan. Pertahankan unduhan hasil asli.
4. Jika format database berubah, jangan menjalankan writer versi lebih lama di skema baru. Pulihkan image yang cocok beserta salinan indeks dan media yang konsisten ke volume terpisah. Simpan volume terakhir sampai pemeriksaan versi dan draf lolos.
5. Catat tag image, arsitektur mesin, versi FFmpeg, browser, font, hasil setiap skenario, waktu render dan temuan terbuka pada catatan rilis. Pekerjaan baru dianggap selesai saat keempat tahap telah diuji dengan koneksi keluar diblokir.

**Verifikasi saat penyusunan rencana** · Contoh YAML berhasil diparse dengan Docker Compose v2.39.2 melalui `docker compose config`. Pemeriksaan meliputi dua service, empat volume, larangan pull, satu port loopback dan backend yang hanya berada di jaringan internal. Docker Engine lokal tidak aktif saat pemeriksaan. Build, startup, integrasi dan seluruh skenario uji rilis di atas masih menunggu implementasi.
