# Operasi server terkelola di satu mesin

Gunakan panduan ini bersama [API terkelola](managed-api.md) dan [sandbox kredit](managed-billing.md). Alur yang diuji memakai satu proses server, satu worker, SQLite dan disk lokal. Pengujian berlangsung di direktori sementara. Tidak ada deployment publik, akses provider asli, transaksi keuangan atau unduhan model.

## Menelusuri satu job

Jalankan perintah dari root checkout dengan akun sistem yang memiliki akses ke direktori data privat. Gunakan nilai `id` dari respons penerimaan job. Perintah ini membaca SQLite lokal dan tidak menjalankan worker.

```powershell
$jobId = Read-Host "ID job"
python -m web.api.managed.ops trace "$env:OSC_MANAGED_ROOT" "$jobId"
```

[Jejak operasional](../web/api/managed/telemetry.py) mengembalikan ID, versi core, status dan tahap terakhir. Setiap elemen `attempts` mewakili satu kali pengambilan job oleh worker.

| Kolom | Cara membaca |
| --- | --- |
| `queue_ms` | Waktu dari penerimaan hingga pengambilan pertama. Pada percobaan berikutnya dihitung dari akhir percobaan sebelumnya, termasuk jeda retry. |
| `source_ms` | Durasi sumber yang lolos pemeriksaan FFprobe pada percobaan tersebut. |
| `stage_ms` | Milidetik antarperubahan tahap menurut jam monotonik. Tahap yang muncul berulang dijumlahkan. `source` meliputi pengambilan dan pemeriksaan sumber, `publish` meliputi pemeriksaan dan penyalinan hasil ke direktori privat. |
| `peak_rss_bytes` | Nilai RSS tertinggi yang tersampel saat mulai, setiap 50 ms dan saat selesai pada Windows atau Linux. Mencakup server dan worker dalam satu proses. Proses anak FFmpeg, VRAM serta lonjakan di antara sampel tidak terhitung. |
| `last_stage`, `outcome` | Tahap terakhir percobaan dan status akhirnya. `retry` berarti worker akan mencoba lagi. Lihat `status` job untuk menghitung kegagalan akhir. |
| `recovered` | Worker menemukan job dalam keadaan berjalan setelah interupsi. Tahap terakhir berasal dari SQLite. Durasi tahap dan RSS yang hilang tetap `null` sehingga waktu mati tidak masuk hitungan. |
| `sandbox_cost` | Estimasi per job dari konfigurasi sandbox bila tersedia. Nilainya dapat berubah selama hasil disimpan dan diunduh. |

Job yang sedang diproses menampilkan tahap terkini. Detail waktu satu percobaan tersimpan saat transaksi penyelesaian atau pengantrean ulang. Job lama bisa tidak mempunyai rincian. Jejak tidak tersedia setelah penghapusan atau kedaluwarsa. Pembersihan membuang catatan percobaan bersama job. Ledger sandbox tetap memiliki catatan transaksi.

Jangan kirim database atau direktori kerja ke sistem log. Laporan lokal membatasi kolom dan nama tahap, tanpa akun, token, kunci idempotensi, URL, path, pesan provider atau transkrip. File sumber, subtitle, hasil dan berkas sementara core dapat berisi konten pribadi. Pisahkan akses ke berkas tersebut dari akses ke laporan. Tinjau juga log proses, proxy dan SDK pada lingkungan tujuan.

## Membuat dan memeriksa cadangan

1. Hentikan penerimaan permintaan. Biarkan job yang sedang berjalan selesai, lalu hentikan server. Antrean yang belum mulai dapat dicadangkan. Jika proses terputus, jalankan kembali versi yang sama agar worker menyelesaikan rekonsiliasi dan pembersihan sebelum pencadangan.
2. Gunakan direktori induk privat yang sudah tersedia, dengan ACL khusus operator dan ruang untuk salinan penuh. Tujuan harus baru, di luar sumber dan direktori publik. Contoh berikut membuat nama unik. Simpan konfigurasi akun, sumber yang disetujui dan rahasia secara terpisah.
3. Jalankan `backup` lalu uji `restore` ke direktori lain. Periksa kode keluar setiap perintah. Jangan arahkan layanan ke salinan uji.

```powershell
$id = [guid]::NewGuid().ToString("N")
$parent = Split-Path -Parent $env:OSC_MANAGED_ROOT
$backup = Join-Path $parent "backup-$id"
$recovered = Join-Path $parent "recovery-$id"
python -m web.api.managed.ops backup "$env:OSC_MANAGED_ROOT" "$backup"
if ($LASTEXITCODE -ne 0) { throw "Pencadangan gagal" }
python -m web.api.managed.ops restore "$backup" "$recovered"
if ($LASTEXITCODE -ne 0) { throw "Pemulihan gagal" }
python -m web.api.managed.ops trace "$recovered" "$jobId"
```

[Perintah operator](../web/api/managed/ops.py) memakai kunci eksklusif worker dan transaksi yang menahan penulis SQLite selama penyalinan. Proses membaca database lewat SQLite Backup API, memeriksa integritas dan menyalin upload terdaftar, indeks hasil dan artefak yang dirujuk job. Berkas `.part`, direktori percobaan, sesi dan pengunci tidak disalin. Snapshot menyertakan `snapshot.json` dengan SHA-256 per berkas. Jumlah `verified_files` kedua perintah harus sama.

Pemulihan memeriksa checksum database, inventaris dari SQLite serta setiap artefak sebelum menampilkan direktori baru. Snapshot harus berasal dari penyimpanan tepercaya. Checksum mendeteksi kerusakan salinan, tanpa membuktikan siapa pembuatnya. Lindungi setiap salinan, termasuk media dan database, dengan kebijakan akses, enkripsi dan masa simpan operator.

| Gejala | Tindakan |
| --- | --- |
| Worker aktif atau masih ada job `running` | Pulihkan dengan versi core asal, lalu hentikan server dengan tertib. |
| Hasil kedaluwarsa atau dihapus tetapi belum bersih | Tunggu pembersihan berikutnya. Periksa berkas terkunci dan izin disk jika baris tetap ada. |
| Salinan gagal diverifikasi | Pertahankan direktori lama. Periksa kapasitas, file sumber dan versi snapshot. Gunakan cadangan lain yang lolos pemeriksaan. |
| Target sudah ada | Pilih direktori baru. Pemulihan tidak menggabungkan database dan hasil lama. |

**Batas pemulihan.** Snapshot hanya memuat data hingga waktu pembuatannya. Sebelum membuka layanan, cocokkan ID, hasil, kuota, reservasi, transaksi dan permintaan penghapusan setelah waktu tersebut dengan catatan yang lebih baru. Jangan membuka antrean bila keadaan saldo atau penghapusan belum jelas. Satu salinan aktif saja yang boleh memproses job. Arahkan `OSC_MANAGED_ROOT` ke direktori pemulihan yang sudah diverifikasi, gunakan konfigurasi pemilik yang sama dan aktifkan kembali server sesuai [panduan API](managed-api.md#menjalankan-satu-server). Hapus salinan uji sesuai kebijakan retensi. Kehilangan seluruh disk tanpa cadangan terbaru belum tercakup.

## Menghentikan worker dan kembali ke versi sebelumnya

- Shutdown normal menunggu job aktif selesai dan menyisakan antrean untuk proses berikutnya. Setelah interupsi paksa, worker memeriksa indeks hasil atau manifest yang tersimpan sebelum mengambil job lain. Analisis yang terputus tanpa hasil tidak dipanggil ulang secara otomatis.
- Sebelum upgrade, hentikan penerimaan job, selesaikan antrean dan buat cadangan. Simpan checkout backend, wheel core, konfigurasi serta versi dependensi yang telah diuji bersama.
- Jika versi core tidak sesuai dengan job aktif atau antrean, startup menolak menjalankan worker. Hentikan proses yang gagal, pasang kembali versi yang cocok lalu jalankan pada data terkini. Periksa ID dan saldo yang sama. Mengganti wheel tidak memerlukan pemulihan database lama.
- Jika perubahan skema membuat data tidak kompatibel, uji pemulihan di direktori privat terpisah dan lakukan rekonsiliasi di atas. Jangan menimpa database sumber.

## Uji kapasitas offline

Siapkan [dependensi tes](../requirements/requirements-test.txt), FFmpeg dengan `lavfi` dan `libx264`, serta FFprobe di PATH. Uji menggunakan sumber sintetis, HTTP lokal, token fiktif, SQLite sementara dan pengganti transkripsi serta analisis. Proses yang dihentikan paksa hanya anak proses milik tes.

```powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$env:PYTHON_DOTENV_DISABLED = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:RUN_LOCAL_LLM_TESTS = "0"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python -m pytest -q -m "not local_llm" tests/test_managed_ops.py tests/test_managed.py tests/test_managed_billing.py
python -m pytest -q -s -m "not local_llm" tests/test_managed_ops.py::test_cpu_queue_over_three_source_lengths
```

Cari baris `CAPACITY`. Enam job diterima sebelum worker mulai. Untuk setiap durasi, hitung rata-rata waktu antre dan waktu tahap, RSS tertinggi dan rasio job gagal terhadap job terminal. Angka uji tercantum di [development plan](plans/opensource-clipping-development-plan.md#tahap-9--kesiapan-produksi). Sampel kecil ini cukup untuk menguji pengukuran. Tetap gunakan satu worker. Sebelum mengubah arsitektur, ukur antrean berkelanjutan, waktu tunggu persentil ke-95, memori seluruh proses termasuk FFmpeg, VRAM, ruang disk dan batas provider pada beban representatif. Menambah proses Uvicorn langsung akan berbenturan dengan kunci worker.

## Tinjauan komponen sebelum rilis

Bukti berikut berasal dari checkout lokal. Pemeriksaan persyaratan eksternal dan persetujuan distribusi komersial masih terbuka.

| Komponen | Bukti lokal dan pemeriksaan yang tersisa |
| --- | --- |
| Kode dan distribusi | [LICENSE](../LICENSE) memuat pemberitahuan hak cipta dan teks MIT. [Wheel](../pyproject.toml) menyertakan lisensi serta modul Python terpilih. Pertahankan pemberitahuan tersebut dan inventarisasi dependensi, build FFmpeg, codec dan artefak yang benar-benar dikirim dalam setiap kanal. |
| Model dan layanan | [Konfigurasi](../clipping/config.py) dan [dependensi](../requirements.txt) mencantumkan Whisper, MediaPipe, opsi YOLO dan Pyannote serta provider eksternal. Catat versi, sumber dan izin untuk setiap bobot dan model. Periksa ketentuan penggunaan komersial, redistribusi dan penyimpanan data setiap provider yang diaktifkan. |
| Font | Preset mengacu antara lain ke Montserrat, Inter, Lora, Anton, Roboto dan Bebas Neue. Beberapa sumber mengikuti `latest`. Tetapkan file dan versi aktual, simpan lisensi serta ketentuan penyertaan dan modifikasi untuk masing-masing. |
| Musik | Ada 15 MP3 dalam lima kategori di checkout. [Panduan BGM](../assets/bgm/README.md) menjelaskan pemilihan acak dan sumber yang disarankan. Bukti izin per rekaman belum terverifikasi. Gunakan koleksi yang sudah diperiksa atau matikan BGM otomatis. |
| Gambar, video dan aset lain | Inventaris lokal mencakup logo dan materi sponsor. Periksa izin merek, B-roll, footage, audio, thumbnail, sumber unggahan dan distribusi ulang hasil untuk kanal tujuan. Dokumentasikan atribusi dan bukti izin per aset. |

Simpan catatan rilis per komponen dengan nama file, versi atau checksum, sumber, pemilik hak, ketentuan yang ditinjau, tanggal dan keputusan. Fitur yang bergantung pada materi yang belum diverifikasi masih memerlukan keputusan pemilik proyek sebelum rilis komersial.
