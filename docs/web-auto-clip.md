# Auto Clip untuk OSC Web

Paket ini menjalankan Auto Clip dan editor pada [localhost port 5173](http://localhost:5173/auto). Semua model, font dan alat render tersedia di image Linux. Editor manual tetap tersedia di **Buka video lokal**.

## Dari video ke klip

1. Buka **Auto Clip**. Tempel link HTTPS publik atau pilih **File lokal**. Gunakan video yang dapat Anda proses. Batas durasi dua jam, unduhan 1 GiB dan unggahan 2 GiB.
2. Pilih maksimal 1–10 klip, target 3–120 detik, rasio dan bahasa. Masukkan topik bila ingin mengutamakan bagian tertentu. SRT opsional mengikuti waktu video asli dan menggantikan Whisper.
3. Pilih **Buat klip otomatis**. Setiap hasil memiliki draf dan riwayat sendiri. Saat seluruh video selesai diproses, buka **Edit klip**, periksa subtitle, potongan, bingkai dan komposisi. Pilih **Ekspor MP4** lalu **Unduh versi ini**. Kembali ke daftar klip untuk melihat ekspor aktif atau mengunduh hasil asli.
4. Untuk membuat klip lain tanpa internet, buka hasil sebelumnya dan pilih **Buat klip lagi**. Link halaman pustaka atau editor memakai video sumber penuh yang tersimpan, tanpa mengunduh ulang. Perubahan pada hasil lama tetap tersimpan. Jika ingin memakai SRT untuk proses baru, lampirkan lagi.

## Pemrosesan lokal

Whisper Base multibahasa memakai CPU int8 dan waktu per kata. MiniLM multibahasa membandingkan isi kandidat dengan topik atau tema utama dan memprioritaskan keragaman. Pemotongan mencoba mengikuti jeda dan akhir kalimat. Hasil bisa lebih pendek, lebih panjang atau lebih sedikit sesuai durasi dan isi rekaman. Jika tidak ada dialog terdeteksi, aplikasi membagi video berdasarkan waktu dan menyediakan editor untuk menambah teks. Periksa hasil pengenalan ucapan sebelum menerbitkan video.

Bingkai awal memakai deteksi wajah OpenCV atau crop tengah, dengan sisi pendek 720 px. Resolusi dan komposisi bisa diubah di editor. Sumber, transkrip, master bersih, MP4 dan draf tersimpan dalam volume Docker. Proses menggunakan antrean yang sama dengan ekspor editor.

Backend hanya terhubung ke jaringan internal. Container links terpisah tanpa volume pengguna menangani unduhan publik dengan yt-dlp. Internet diperlukan saat pengambilan awal link publik. Link yang membutuhkan login, cookie, video live, proteksi akses atau format streaming tertentu dapat gagal. Gunakan file lokal bila sumber tidak bisa diunduh. Alur ini tidak mengirim isi video ke layanan AI luar.

## Memasang paket siap pakai

Jalankan dari direktori paket Auto Clip yang berisi osc-editor-auto.tar. Docker Desktop harus memakai Linux containers.

```powershell
./editor-offline.ps1 Verify
./editor-offline.ps1 Install
./editor-offline.ps1 Start -Project osc-local -Port 5173
./editor-offline.ps1 Check -Project osc-local -Port 5173
```

Skrip mengenali paket Auto Clip otomatis. Deteksi kamera sudah tersedia. Tidak perlu opsi Vision. Ikuti prosedur Stop, Backup, CheckBackup dan Restore dalam [panduan editor](web-editor-offline.md) untuk melindungi keempat volume. Jangan gunakan penghapusan volume untuk memperbarui layanan.

## Membangun dari kode

Build pertama memerlukan jaringan untuk memasang pustaka dan kedua model. Perintah berikut dijalankan dari akar repositori. Paket yang sudah dibangun dapat dijalankan tanpa build, unduhan dependensi, atau akses ke penyedia AI.

```powershell
docker compose -p osc-local -f docker-compose.offline.yml -f docker-compose.auto.yml build
docker compose -p osc-local -f docker-compose.offline.yml -f docker-compose.auto.yml up -d --no-build --pull never --wait
npm.cmd --prefix web/dashboard ci
node scripts/package-editor.mjs dist/osc-editor-auto --auto
```

Untuk pengujian terisolasi, gunakan nama proyek lain dan atur OSC_WEB_PORT ke 5198 sebelum menjalankan Compose. Uji membuat job baru dan hanya mengubah klip pada job tersebut.

```powershell
$env:EDITOR_URL='http://localhost:5198'
$env:EDITOR_CHANNEL='chrome'
$env:EDITOR_AUTO='1'
npm.cmd --prefix web/dashboard run test:editor:e2e
Set-Location web/dashboard
./node_modules/.bin/playwright.cmd test tests/auto.spec.js --workers=1
```

Tanpa AUTO_TEST_LINK, pengujian memakai video sintetis dengan SRT. Untuk menguji jalur link, atur AUTO_TEST_LINK ke link pustaka atau video HTTPS berbahasa Inggris yang berisi dialog untuk setidaknya dua klip. Uji memeriksa dua draf independen, pemutaran normal, perubahan subtitle, ekspor, unduhan dan pemuatan ulang.
