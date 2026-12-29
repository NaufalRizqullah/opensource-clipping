# Rencana LLM Usage & Cost Analytics

**Hasil tahap ini** — Setiap pemanggilan [CLI](../../main.py) untuk clipping, termasuk dari Colab atau Kaggle, menghasilkan `outputs/llm_usage.json`. Buka file itu di panel Output untuk melihat total dan menelusuri permintaan yang membentuk biaya. Format dan lokasi manifest lama tetap.

```text
outputs/
├── llm_usage.json           ← satu laporan untuk satu atau banyak URL
├── batch_manifest.json      ← hanya pada batch
└── video_1_…/               ← pada mode tunggal, berkas berikut langsung di outputs/
    ├── ai_run_meta.json
    ├── gemini_response.json
    └── render_manifest.json
```

## Urutan implementasi

1. **Simpan riwayat lokal.** Buat satu `execution_id` untuk setiap pemanggilan dan satu `video_id` untuk setiap posisi URL, termasuk URL berulang. Tandai antrean, waktu mulai, durasi, status dan hasil. Perbarui JSON selama eksekusi dengan penggantian berkas atomik. Kegagalan menulis analitik harus memberi peringatan dan membiarkan clipping berjalan.
2. **Catat percobaan berbayar maupun gagal.** Gunakan tahap dan siklus retry di [orchestrator](../../clipping/providers/orchestrator.py). Ambil data respons di adapter Gemini, NVIDIA, vLLM dan [LiteLLM](../../clipping/providers/litellm.py), termasuk [voice-over](../../clipping/voiceover.py). Permintaan yang gagal validasi setelah respons tetap bisa dikenakan biaya. Lewati reservasi kuota, perkiraan token prompt, pembacaan cache dan checkpoint yang sudah selesai.
3. **Hitung biaya per permintaan.** Simpan nilai USD desimal, sumber biaya dan tarif yang berlaku saat permintaan selesai. Prioritaskan nilai USD dari provider, lalu tarif khusus pengguna dan estimasi SDK atau tabel tarif. Jangan mengubah tarif historis saat konfigurasi berubah.
4. **Hubungkan ke hasil clipping.** Ambil kandidat beserta timestamp dari [runner](../../clipping/runner.py) dan hasil MP4 terverifikasi dari [engine](../../clipping/service.py). Pertahankan hasil parsial, kegagalan, pembatalan dan video yang masih mengantre. Pisahkan durasi pipeline dari waktu respons LLM.
5. **Uji tanpa panggilan berbayar.** Periksa ulang total dari daftar permintaan, termasuk retry dan pemakaian bersama. Jalankan pengujian regresi CLI, cache, provider dan manifest.

## Cara membaca laporan

- Jalankan perintah clipping seperti biasa. Untuk melihat biaya eksekusi terakhir di notebook, baca `executions[-1]`. Semua nominal USD ditulis sebagai string desimal agar presisi tetap terjaga. Timestamp memakai UTC.

```python
import json
from pathlib import Path

report = json.loads(Path("outputs/llm_usage.json").read_text(encoding="utf-8"))
run = report["executions"][-1]
summary = run["summary"]
print(run["status"], summary["requests"], "permintaan")
if summary["cost_complete"]:
    print("Biaya LLM (USD)", summary["llm_cost_usd"])
else:
    print("Subtotal LLM (USD)", summary["known_llm_cost_usd"])
    print("Permintaan tanpa biaya yang diketahui", summary["unknown_cost_requests"])
```

- `global_usage` merangkum semua eksekusi dalam file. `latest_execution_id` menunjuk eksekusi terakhir. Telusuri `executions[] → videos[] → requests[]`. Setiap permintaan memiliki ID unik. `parent_request_id` menghubungkan retry ke percobaan sebelumnya.
- `by_day` memakai tanggal permintaan. `by_model` menampilkan provider, rute LiteLLM bila tersedia, dan model aktual atau nama yang diminta. `source` menyimpan platform. Indeks video dimulai dari 1 mengikuti urutan URL di CLI. Judul dan durasi sumber bisa kosong jika metadata tidak tersedia.
- `pipeline_stages` mencatat waktu nyata per tahap video. `stages` menjumlahkan waktu respons LLM. Jangan menjumlahkan kedua durasi karena analisis sudah termasuk dalam waktu pipeline.
- `summary` berisi rekap penggunaan, biaya dan klip. `stages` mengelompokkan permintaan menurut tahap nyata, misalnya `single_inference`, `chunk_inference`, `shortlist_selection`, `edit_metadata`, `publishing_metadata` dan `voiceover_inference`. Satu panggilan dapat sekaligus menghasilkan judul, caption dan timestamp.
- `shared_requests` menampung panggilan milik eksekusi tanpa video tertentu. Masukkan sekali dalam total global dan eksekusi. Pipeline saat ini menganalisis tiap video sendiri.
- `total_tokens` menghitung input dan output sekali. Token cache termasuk input. Token penalaran yang sudah dilaporkan dalam output tidak ditambahkan lagi. Biaya retry merupakan bagian dari biaya LLM.
- `llm_cost_usd` dan `total_cost_usd` bernilai `null` jika ada biaya yang belum diketahui. `known_llm_cost_usd` menunjukkan subtotal yang tersedia. `unknown` berarti data kurang, `free` berarti tarif atau biaya nol dinyatakan eksplisit. `estimated` dan `actual` membedakan perhitungan dari biaya yang dilaporkan provider. Biaya transkripsi API untuk Whisper lokal atau subtitle YouTube adalah nol. Biaya GPU, listrik dan penyimpanan di luar cakupan.
- Kandidat dimulai dengan `review_status: "pending"`. Ekspor MP4 dan penerimaan pengguna dihitung terpisah. Hanya `accepted` yang dihitung sebagai usable. Rasio penerimaan = diterima / kandidat × 100. Biaya per kandidat atau per usable clip = biaya LLM / jumlah terkait. Biaya keseluruhan per usable clip memakai total biaya pemrosesan. Hitung dari total pada level yang dipilih. Penyebut nol menghasilkan `null` (N/A).
- Jika sudah menilai klip, Anda bisa mengubah `review_status` di `clips[]` menjadi `accepted` atau `rejected` saat CLI berhenti. Ringkasan dihitung ulang saat eksekusi berikutnya. Video tanpa highlight berstatus `failed` di analitik. Status pada manifest lama tetap mengikuti perilaku CLI semula.
- Catat metadata teknis yang diperlukan saja. Hindari URL bertanda tangan, kredensial, header, prompt, transkrip, isi jawaban dan pesan kesalahan mentah. Simpan kategori kesalahan yang aman.

## Tarif khusus

Arahkan variabel lingkungan `OSC_LLM_PRICING` ke file JSON lokal. Gunakan kunci `provider:model` dengan nama model persis seperti konfigurasi. Untuk LiteLLM, pertahankan prefiks model. Contoh berikut memakai angka simulasi dan nama alias Ofox Hosted yang perlu disesuaikan dengan akun.

```json
{
  "litellm:openai/ofox-hosted": {
    "input_per_million": "0.50",
    "output_per_million": "1.50",
    "cached_per_million": "0.10"
  },
  "vllm:local-model": {
    "input_per_million": "0",
    "output_per_million": "0"
  }
}
```

Gunakan USD per satu juta token. Jika tarif cache khusus tidak diberikan, gunakan tarif input. Untuk paket gratis yang sudah dipastikan, set kedua tarif ke nol. Model bawaan `gemini-3-flash-preview` memakai estimasi teks Standard berbayar dari [tarif Gemini](https://aistudio.google.com/docs/pricing#gemini-3-flash-preview). Sesuaikan tarif jika paket berbeda. Laporan juga dapat memakai [estimasi biaya LiteLLM](https://docs.litellm.ai/docs/completion/token_usage) saat tersedia. Nilai estimasi dapat berbeda dari tagihan.

Di Colab atau Kaggle, jalankan ini di kernel yang menjalankan CLI setelah menyimpan file tarif.

```python
import os
os.environ["OSC_LLM_PRICING"] = "/path/to/pricing.json"
```

Untuk PowerShell gunakan `$env:OSC_LLM_PRICING = (Resolve-Path .\pricing.json).Path`. Konfigurasi ini hanya mengatur perhitungan biaya. Nama model dan kredensial tetap mengikuti pengaturan provider.

## Penyimpanan dan batas tahap ini

Riwayat mencakup eksekusi di folder output yang sama. Unduh `llm_usage.json` sebelum runtime Kaggle/Colab berakhir, lalu pulihkan ke `outputs/` sebelum eksekusi berikutnya. Jika menjalankan ulang video di folder kerja lain, laporan mengikuti folder tersebut. Gunakan satu proses CLI per folder karena file sumber dan manifest juga dipakai bersama. Jika runtime dipaksa berhenti, snapshot terakhir dapat masih berstatus `running`.

**Tahap lanjutan** mencakup antarmuka peninjauan klip, dashboard riwayat dengan grafik dan filter tanggal/provider/model/status/ID, pencarian dan paginasi log, impor lintas folder, ekspor CSV serta pengaturan tarif lewat UI. Laporan CLI ini berdiri sendiri dan tidak mengubah penagihan Studio.

## Kriteria penerimaan

| Skenario | Hasil yang diperiksa |
| --- | --- |
| Satu URL lalu batch pada folder yang sama | Dua ID berbeda, total global sama dengan penjumlahan log dan manifest lama tetap terbaca. |
| Gagal validasi lalu retry | Kedua panggilan tercatat dengan relasi induk dan biaya masing-masing. |
| Gagal sebelum inferensi, cache, batal | Tidak ada permintaan rekaan. Status video yang belum mulai tetap terlihat. |
| Sebagian render gagal | Kandidat, MP4 valid dan klip yang diterima mempunyai hitungan terpisah. |
| Tarif khusus, data kosong, request bersama | Tarif historis stabil, biaya tak diketahui ditandai, biaya bersama dihitung sekali. |
| Data sensitif dan gangguan I/O | Tidak ada rahasia di JSON. Kegagalan analitik tidak menggagalkan render. |
