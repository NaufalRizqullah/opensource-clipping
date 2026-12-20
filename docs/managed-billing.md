# Sandbox kredit dan penggunaan

Sandbox di [server terkelola](managed-api.md) menguji reservasi, penyelesaian dan pengembalian kredit dengan SQLite lokal. Fitur ini nonaktif secara default. Mode biasa tetap memakai kuota harian dan batas job aktif dari Tahap 7. Tidak ada penyedia pembayaran, nomor kartu, invoice, uang asli atau koneksi marketplace.

## Konfigurasi operator

Gunakan direktori data uji terpisah. Siapkan dependensi dan variabel server seperti pada [panduan API](managed-api.md#menjalankan-satu-server). Contoh PowerShell ini membuat dua identitas fiktif dan saldo awal untuk akun Studio. Nilai tarif adalah angka ilustratif dalam satuan simulasi.

```powershell
$env:OSC_MANAGED_ROOT = Join-Path $env:LOCALAPPDATA "OpenSourceClipping-Trial"
$alice = python -c "import secrets; print(secrets.token_urlsafe(32))"
$market = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:OSC_MANAGED_TOKENS = @{alice=$alice; market=$market} | ConvertTo-Json -Compress
$env:OSC_MANAGED_SANDBOX = @'
{
  "accounts": {
    "alice": {"channel": "saas", "max_seconds": 120},
    "market": {"channel": "marketplace", "max_seconds": 60}
  },
  "grants": [{"event_id": "trial-alice-001", "owner": "alice", "credits": 3}],
  "rates": {
    "worker_second": 1000,
    "gpu_second": 0,
    "input_1k": 0,
    "output_1k": 0,
    "storage_gib_day": 1000000,
    "transfer_gib": 1000000
  }
}
'@
python -m uvicorn web.api.managed.app:create_app --factory --workers 1 --host 127.0.0.1 --port 8010
```

Menjalankan server dengan sandbox hanya mengubah pencatatan penggunaan dan kredit. Mengirim video ke server sungguhan tetap dapat memakai kuota provider serta mengunduh model. Untuk pengujian tanpa inferensi gunakan pytest di bagian terakhir.

- Setiap nama di `OSC_MANAGED_TOKENS` membutuhkan satu entri di `accounts`. Batas `max_seconds` wajib berupa bilangan bulat positif yang tidak melebihi batas server. Kebijakan dan tarif untuk sebuah job dicatat saat job diterima.
- Identitas `saas` bisa masuk ke [Studio](managed-studio.md) dan memakai API Bearer dengan saldo yang sama. Identitas `marketplace` menggunakan API Bearer saja. Akses tersebut dianggap sudah termasuk dalam hak uji eksternal. Batas durasi, kuota harian dan konkurensi tetap berlaku. Tidak ada pemberian atau potongan kredit SaaS untuk akun marketplace.
- Pengguna tidak dapat memilih kanal, durasi terukur, saldo atau tarif melalui payload job. Kanal terikat pada identitas saat konfigurasi pertama. Gunakan identitas terpisah untuk kanal lain. Setelah sandbox digunakan, server menolak membuka direktori yang sama tanpa konfigurasi sandbox. Untuk kembali ke mode biasa, jalankan dengan direktori biasa.
- Operator memberi saldo melalui event `grants` saat startup. Setiap event memerlukan ID unik, akun SaaS dan kredit bulat positif. Saat menambah saldo gunakan ID baru. Mengulang event yang identik tidak menambah saldo lagi. Penggunaan ulang ID dengan penerima atau jumlah berbeda membatalkan seluruh batch startup. Menghapus entri konfigurasi tidak menghapus transaksi lama. Saldo uji tidak kedaluwarsa otomatis.

## Aturan kredit uji

Satu kredit mewakili satu menit sumber yang dimulai. FFprobe memeriksa durasi kontainer dan trek video. Server memakai durasi terpanjang dalam milidetik, lalu membagi dengan 60.000 dan membulatkan ke atas. Video 60 detik memakai satu kredit dan video 60,001 detik memakai dua. Jumlah klip keluaran tidak mengalikan tagihan.

| Kejadian | Perubahan saldo uji |
| --- | --- |
| MP4 diterima sebagai job | Tahan kredit berdasarkan durasi upload yang sudah diperiksa. Upload saja tidak mengurangi saldo. |
| URL diterima atau durasi upload lama belum diketahui | Tahan sesuai batas durasi akun. Worker memeriksa durasi sebelum analisis. |
| Saldo tidak cukup | Kembalikan HTTP 402 `INSUFFICIENT_CREDITS`. Seluruh transaksi dibatalkan, termasuk perubahan kuota harian. |
| `completed` atau `partial` dengan hasil valid | Gunakan kredit sesuai durasi sumber dan kembalikan selisih. |
| `failed` atau `cancelled`, termasuk pembatalan dengan hasil parsial | Kembalikan semua kredit yang ditahan. Kuota harian dari job yang telah diterima tetap terpakai. |
| Retry sementara atau restart | Pertahankan reservasi awal sampai status terminal tersimpan. |
| Job dihapus atau kedaluwarsa | Berkas dan riwayat mengikuti retensi. Catatan pemakaian, transaksi dan hash kunci permintaan dipertahankan untuk audit. Gunakan kunci baru untuk job baru. |

[Store](../web/api/managed/store.py) menggunakan `BEGIN IMMEDIATE` untuk memasukkan job, memperbarui kuota dan menahan kredit dalam satu transaksi. Penyelesaian dan pelepasan saldo berada dalam transaksi yang sama dengan status akhir. [Ledger](../web/api/managed/billing.py) menggunakan ID event unik dan maksimal satu event per jenis per job. Perubahan dan penghapusan baris event melalui UPDATE dan DELETE ditolak. Saldo dihitung dari event, termasuk setelah restart.

- Kredit ditahan = jumlah `reserve` dikurangi `settle` dan `release`.
- Kredit tersedia = jumlah `grant` dikurangi kredit ditahan dan jumlah `settle`.

Operator bisa merekonsiliasi saldo uji di database privat `managed-v1/jobs.sqlite3` melalui kueri baca berikut.

```sql
SELECT owner, kind, SUM(credits) AS credits, COUNT(*) AS events
FROM credit_events
GROUP BY owner, kind
ORDER BY owner, kind;
```

## Penggunaan dan biaya

`GET /api/v1/jobs` menampilkan `quota.credits` ketika sandbox aktif. `GET /api/v1/jobs/{id}/usage` hanya tersedia bagi pemilik job selama riwayat tersedia. Respons memuat kanal, event per job, `usage` dan `sandbox_cost`. Job lama yang diterima sebelum aktivasi tetap mengikuti kebijakan sebelumnya.

[Pengukur](../web/api/managed/usage.py) menghitung komponen berikut memakai tarif bilangan bulat nonnegatif dalam satuan simulasi yang ditentukan operator.

| Komponen | Data dan rumus |
| --- | --- |
| Komputasi | `worker_ms / 1000 × worker_second`. Waktu proses per percobaan termasuk pengambilan URL, pengecekan sumber, core dan penyiapan hasil. Waktu menunggu antrean dikecualikan. Setelah gangguan proses, waktu yang tidak dapat diukur tetap kosong. |
| GPU | `gpu_ms / 1000 × gpu_second`. Hanya ada jika core melaporkan `gpu_seconds` terukur. Durasi worker tidak digunakan untuk memperkirakan detik GPU. |
| Inferensi | Jumlah `prompt_tokens` dan `completion_tokens` dari `ai_run_meta.json` masing-masing dikalikan `input_1k` dan `output_1k` lalu dibagi 1.000. Tidak semua provider melaporkan token. |
| Penyimpanan hasil | Jumlah byte direktori hasil termasuk indeks × detik tersimpan × `storage_gib_day` dibagi 2³⁰ dan 86.400. Nilai berubah selama berkas tersimpan. Ukuran sumber dilaporkan terpisah. Biaya upload bersama, file sementara dan SQLite belum dialokasikan ke setiap job. |
| Transfer keluar | Byte isi respons video, pratinjau Range, subtitle dan thumbnail yang dikirim aplikasi × `transfer_gib` dibagi 2³⁰. Unduhan ulang menambah byte, tanpa potongan kredit baru. Tidak termasuk header atau overhead jaringan. |

`per_job` menjumlahkan semua komponen. `per_source_minute` membagi total tersebut dengan durasi sumber dalam menit tanpa pembulatan kredit. Tarif yang tidak diberikan atau data yang tidak tersedia untuk tarif positif menghasilkan `null` pada komponen dan total terkait. Tarif eksplisit nol berarti komponen dikecualikan dari skenario. Angka simulasi ini tidak mengubah saldo kredit.

## Verifikasi offline

```sh
python -m pytest -q -m "not local_llm" tests/test_managed_billing.py tests/test_managed.py tests/test_managed_studio.py
node --test tests/studio.test.cjs
```

[Tes kredit](../tests/test_managed_billing.py) menguji permintaan bersamaan, event duplikat, kebijakan kanal, pembatalan, kegagalan, hasil parsial, restart, penghapusan dan perhitungan biaya. [Uji browser opsional](managed-studio.md#uji-offline) menggunakan dua akun SaaS fiktif, media sintetis, renderer CPU dan pengganti provider. Lihat [hasil Tahap 8](plans/opensource-clipping-development-plan.md#tahap-8--kuota-penggunaan-dan-penagihan). Harga uang asli, paket berbayar dan pembagian pendapatan belum ditentukan.
