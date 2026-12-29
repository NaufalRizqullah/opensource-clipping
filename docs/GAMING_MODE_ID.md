# Mode Gaming

[← README Indonesia](README_ID.md#mode-gaming) · [English](GAMING_MODE.md) · **Bahasa Indonesia** · [Opsi CLI](#opsi-cli) · [Notebook Kaggle](../notebooks/opensource-clipping-gaming.ipynb)

**Gaming Split** mengubah rekaman yang sudah memuat webcam menjadi klip vertikal 9:16. Webcam tampil di atas dan bagian tengah gameplay mengisi sisanya. Mulai dengan **1:1** agar lebih banyak area permainan terlihat. Coba **3:4** jika objek utama kecil dan sering berada di tengah.

**[Coba pratinjau crop interaktif](https://naufalrizqullah.github.io/opensource-clipping/studio/gaming-crop.html?lang=id&sample=ishowspeed)** atau buka [pratinjau lokal](studio/gaming-crop.html) di browser. Pilih contoh iShowSpeed atau MiawAug, ubah pembagian layar, atau tandai area webcam di video sendiri. Contoh memakai hasil deteksi yang sudah disimpan. Video Anda tetap di perangkat.

1. Pilih **iShowSpeed** dan ubah **Crop game** dari **1:1** ke **3:4**. Perhatikan garis biru dan ukuran perahu di pratinjau.
2. Nonaktifkan **Sesuaikan tinggi panel dengan rasio webcam** dan geser tinggi ke **50%**. Centang **Gunakan koordinat hasil deteksi sebagai crop manual** untuk membandingkan tepi buram dengan tampilan webcam yang lebih dekat.
3. Pilih **MiawAug** untuk mencoba webcam di sisi lain. Klik **Salin opsi** lalu tempel hasilnya setelah `python main.py --url "URL_VIDEO" --clips 1`. Deteksi pertama yang meyakinkan mengunci area webcam untuk semua klip berikutnya dari video yang sama dalam satu proses. Jika belum ditemukan, klip itu memakai crop tengah 9:16 dan deteksi dicoba lagi pada klip berikutnya. Pratinjau debug tetap mendeteksi wajah untuk kotak kuning tanpa mengubah area terkunci. Jika posisi webcam berubah di tengah rekaman, periksa pratinjau atau tentukan area manual.

## Mulai cepat

Jalankan dari folder utama proyek dan ganti `URL_VIDEO` dengan tautan rekaman. Perintah ini meminta satu klip dengan deteksi posisi webcam **dan** tinggi panel otomatis.

```bash
python main.py --url "URL_VIDEO" --clips 1 --layout gaming-split --auto-facecam-height
```

Ada tiga pengaturan yang bisa diubah secara terpisah. Urutan pembagian layar di panduan ini selalu **webcam dulu, lalu gameplay**.

| Pengaturan | Bawaan CLI | Cara mengubah |
|---|---|---|
| Posisi webcam | `--facecam-roi auto` | Deteksi wajah yang stabil di kiri atau kanan, atau masukkan koordinat dalam piksel sumber. |
| Tinggi panel | `--top-ratio 0.35` → 35/65 | Gunakan `--auto-facecam-height` untuk mengikuti rasio webcam atau pilih porsi tetap seperti `0.50`. |
| Tampilan gameplay | `--game-crop 1:1` | Pilih `3:4` untuk crop awal yang lebih sempit. Pertahankan `--ratio 9:16` untuk hasil akhir. |

## Apa yang terlihat pada 1:1 dan 3:4

**Pada 1:1, panel bawah terisi penuh, tetapi sebagian video sumber 16:9 tetap terpotong.** Pertama, aplikasi mengambil area terbesar di tengah video sesuai rasio pilihan. Kedua, area itu dipotong lagi agar pas dengan ruang di bawah webcam. Proporsi gambar tetap terjaga.

![Garis putus-putus kuning menandai crop awal pada video iShowSpeed. Garis biru menunjukkan bagian yang terlihat setelah pembagian 35/65.](assets/gaming/crop-id.webp)

[Rekaman iShowSpeed](https://www.youtube.com/watch?v=kR8bhkVAgBY) ini berukuran **1920×1080**. Pada hasil **1080×1920** dengan pembagian **35/65**, tinggi webcam 672 piksel dan gameplay 1248 piksel. Kedua pilihan mengisi panel bawah yang sama, yaitu 1080×1248.

| Crop game | Crop awal pada sumber | Piksel sumber yang terlihat | Efeknya |
|---|---|---|---|
| `1:1` | 1080×1080 | **935×1080** | Total 145 piksel terpotong dari sisi kiri dan kanan. Seluruh tinggi sumber dan lebih banyak area laut di sekitar perahu tetap terlihat. |
| `3:4` | 810×1080 | **810×936** | Bagian atas dan bawah masing-masing terpotong 72 piksel. Perahu terlihat lebih besar dan sebagian jejak airnya hilang. |

Peta kecil di ujung kiri hilang pada kedua pilihan. Informasi permainan di luar area crop tidak ikut tampil. Webcam yang tertanam di video juga bisa terlihat dua kali jika posisinya masuk ke area crop gameplay.

**Kenapa hasil 1:1 dan 3:4 kadang sama?** Pada pembagian **25/75**, ukuran panel bawah 1080×1440, tepat 3:4. Di video ini, crop persegi dipotong lagi hingga menyisakan area tengah 810×1080 yang sama dengan crop 3:4. Perbedaannya kembali terlihat pada 35/65 atau 50/50.

## Tinggi otomatis

Aplikasi menentukan area webcam sekali untuk setiap klip. Lebarnya disesuaikan dengan lebar kanvas, lalu tingginya dibulatkan ke piksel genap terdekat. Gameplay mendapat sisa tinggi layar. Jika hanya `--game-crop` yang diubah, tampilan webcam tetap sama.

### MiawAug di kanan bawah

![Pratinjau deteksi MiawAug di kiri dan hasil otomatis 1:1 serta 3:4 di kanan. Kedua hasil memakai tinggi webcam 38,6%.](../assets/images/gaming-split-id.png)

Pada [rekaman MiawAug](https://www.youtube.com/watch?v=dfw0pub48eo), MediaPipe menemukan area webcam **621×427** di **(1299, 653)**. Saat lebarnya menjadi 1080 piksel, panel atas membutuhkan **742 piksel**. Gameplay mendapat **1178 piksel**, sehingga pembagiannya **38,6/61,4**. Karena latar webcam transparan, sebagian gambar game di belakang streamer ikut masuk ke kotak webcam.

- **Otomatis 1:1** mempertahankan 990×1080 piksel sumber. Lebih banyak bagian mesin kasir dan layarnya terlihat.
- **Otomatis 3:4** mempertahankan 810×884 piksel. Uang di laci terlihat lebih besar, tetapi bagian atas layar kasir dan tepi kanannya terpotong.

```bash
python main.py --url "URL_VIDEO" --clips 1 --layout gaming-split --auto-facecam-height --game-crop 3:4
```

### iShowSpeed di sisi kiri

![Hasil otomatis 1:1 dan 3:4 di samping dua versi 50/50. Area terdeteksi memiliki tepi buram, sementara area manual dipotong dari tengah.](assets/gaming/facecam-id.webp)

Webcam **388×241** di **(0, 461)** menghasilkan tinggi webcam **670 piksel** dan gameplay **1250 piksel**, atau **34,9/65,1**. Pada dua contoh pertama, webcam pas tanpa tepi buram. Gameplay memakai **933×1080** piksel untuk 1:1 dan **810×938** untuk 3:4.

Dua klip terakhir sama-sama memakai **50/50 dan 1:1**. Perbedaannya terletak pada cara memilih area webcam.

| Pengaturan webcam | Hasil pada panel atas setinggi 960 piksel |
|---|---|
| Area terdeteksi, tinggi tetap | Seluruh webcam 388×241 tetap terlihat. Ruang kosong di atas dan bawah diisi latar buram. |
| Area manual, tinggi tetap | Bagian tengah 271×241 memenuhi panel. Streamer terlihat lebih besar dan sisi ruangan terpotong. |

Untuk mempertahankan seluruh area yang dipilih manual tanpa tepi buram, gabungkan `--facecam-roi` dengan `--auto-facecam-height`. Jika tinggi otomatis tidak menyisakan ruang untuk gameplay, aplikasi memakai porsi manual.

## Contoh manual

Untuk membagi layar secara manual, hilangkan `--auto-facecam-height`. Biarkan `--facecam-roi auto` jika hanya ingin mengatur tinggi. Contoh ini mempertahankan seluruh webcam yang terdeteksi dan membagi layar sama rata.

```bash
python main.py --url "URL_VIDEO" --clips 1 --layout gaming-split --top-ratio 0.50 --game-crop 1:1
```

Untuk menentukan area webcam juga, buka [pratinjau crop](studio/gaming-crop.html) di browser lokal dan pilih video dengan resolusi yang sama seperti hasil unduhan. Seret kotak mengelilingi webcam, lalu salin `x:y:lebar:tinggi`. Titik awal koordinat berada di kiri atas. Contoh ini memakai video iShowSpeed **1920×1080**. Ukur ulang jika resolusi sumber atau posisi webcam berubah.

```bash
python main.py --url "URL_VIDEO" --clips 1 --layout gaming-split --source-height 1080 --facecam-roi 0:461:388:241 --top-ratio 0.35 --game-crop 1:1
```

![Empat hasil manual iShowSpeed. Setiap pasangan membandingkan 1:1 dan 3:4 pada pembagian 35/65 atau 50/50.](assets/gaming/manual-id.webp)

Pertahankan koordinat webcam dan ubah dua opsi terakhir. Angka di bawah gambar menunjukkan **ukuran area gameplay yang diambil dari sumber** sebelum diperbesar.

| Pembagian | Opsi | Tinggi panel dalam piksel | Gameplay yang terlihat |
|---|---|---|---|
| 35/65 | `--top-ratio 0.35 --game-crop 1:1` | 672 / 1248 | 935×1080 |
| 35/65 | `--top-ratio 0.35 --game-crop 3:4` | 672 / 1248 | 810×936 |
| 50/50 | `--top-ratio 0.50 --game-crop 1:1` | 960 / 960 | 1080×960 |
| 50/50 | `--top-ratio 0.50 --game-crop 3:4` | 960 / 960 | 810×720 |

Panel gameplay yang lebih pendek bisa memperlihatkan **lebih banyak sisi kiri dan kanan, tetapi lebih sedikit bagian atas dan bawah**. Bandingkan kedua versi 1:1. Pada 50/50, seluruh lebar persegi awal terlihat dan yang terpotong justru tingginya.

## Subtitle

![Contoh subtitle pada garis pembatas 35/65, otomatis, dan 50/50, diikuti klip tanpa subtitle dan klip 9:16 biasa.](assets/gaming/subtitles-id.webp)

Subtitle aktif secara bawaan. Teks dipusatkan tepat di batas webcam dan gameplay. Pada klip 1080×1920, titik tengah teks berada 672 piksel dari atas untuk 35/65, 742 piksel pada contoh otomatis MiawAug, dan 960 piksel untuk 50/50. Pada klip 9:16 biasa atau saat webcam gagal terdeteksi, subtitle tetap di posisi bawah seperti biasa.

Untuk hasil tanpa subtitle, tambahkan `--no-subs` di CLI, atur `USE_SUBTITLES = False` di Kaggle, atau gunakan `subtitles=False` pada `ClipRequest`. Transkrip tetap bisa dipakai untuk memilih cuplikan. Contoh Dev Mode di bawah memakai `--no-subs` agar area crop mudah dilihat. Hapus opsi itu untuk menampilkan subtitle pada hasil vertikal.

Di pratinjau interaktif, hilangkan centang **Subtitle (teks contoh)** untuk menyembunyikan teks dan menyertakan `--no-subs` saat menyalin opsi CLI.

## Dev Mode

Gunakan tampilan berdampingan untuk memeriksa hasil crop. Panel kiri pada [contoh MiawAug](#miawaug-di-kanan-bawah) menunjukkan tampilan deteksi.

```bash
python main.py --url "URL_VIDEO" --clips 1 --layout gaming-split --auto-facecam-height --no-hook --no-broll --no-bgm --no-subs --dev-mode-with-output-merge
```

- **Kuning** menandai kandidat wajah dari sampel terdekat. Waktu yang tertera menunjukkan posisi sampel di video sumber. Jika area webcam dipilih manual, deteksi wajah dilewati.
- **Hijau** menandai bagian webcam yang dipakai. **Biru** menandai area akhir gameplay. Persentase kedua panel ada di bawah. Pada alat pratinjau crop, garis kuning putus-putus menunjukkan crop awal game.
- Jika tidak ada wajah yang stabil atau ada dua kandidat yang sama kuat, hasilnya berupa **crop tengah 9:16** dengan 0% webcam. Gunakan `--facecam-roi` untuk webcam di tengah, kamera grup, atau area yang sulit dideteksi.
- Area crop tetap sama selama satu klip, termasuk pada potongan dan hook dari rekaman yang sama. B-roll hanya menutupi panel gameplay.

### Contoh lanjutan

Setelah memasang paket tambahan `yolo`, gunakan perintah ini untuk memakai YOLO, tinggi otomatis, dan crop gameplay 3:4. Klip vertikal dan video debug disimpan terpisah dengan audio asli.

```bash
python main.py --url "URL_VIDEO" --clips 1 --layout gaming-split --ratio 9:16 \
  --source-height 1080 --render-height 1080 \
  --face-detector yolo --yolo-size 8m --facecam-roi auto \
  --auto-facecam-height --game-crop 3:4 --dev-mode-with-output \
  --no-hook --no-broll --no-bgm --no-subs
```

## Opsi CLI

| Argumen | Bawaan | Keterangan |
|---|---|---|
| `--url` | Wajib | Satu URL video atau beberapa URL yang dipisahkan spasi. Koordinat manual berlaku untuk semua video dalam satu proses. |
| `--clips` | `7` | Jumlah klip yang diminta per video. Gunakan `1` untuk memeriksa tampilan terlebih dahulu. |
| `--layout` | `standard` | Pilih `gaming-split` untuk menempatkan webcam di atas gameplay. |
| `--ratio` | `9:16` | Rasio hasil yang wajib dipakai untuk Gaming Split. Gunakan `--game-crop` untuk mengubah tampilan gameplay. |
| `--facecam-roi` | `auto` | Cari webcam yang posisinya stabil di kiri atau kanan. Isi `x:y:lebar:tinggi` dalam piksel sumber untuk melewati deteksi. |
| `--auto-facecam-height` | Nonaktif | Sesuaikan tinggi panel atas dengan rasio webcam tiap klip. Berlaku untuk area otomatis maupun manual. |
| `--top-ratio` | `0.35` | Porsi tinggi webcam secara manual, lebih dari 0 dan kurang dari 1. Gunakan `0.35` untuk 35/65 atau `0.50` untuk 50/50. Nonaktifkan tinggi otomatis agar nilai ini berlaku. |
| `--game-crop` | `1:1` | Pilih crop awal persegi yang lebih luas atau `3:4` yang lebih sempit. Bagian tengah dipotong lagi agar panel bawah terisi tanpa mengubah proporsi gambar. |
| `--face-detector` | `mediapipe` | Gunakan MediaPipe di CPU atau pasang paket tambahan `yolo` dan pilih `yolo` untuk memakai GPU. Hanya berlaku untuk deteksi otomatis. |
| `--yolo-size` | `8m` | Varian model YOLO. Pilih `8n`, `8s`, `8m`, `8n_v2` atau `9c`. |
| `--source-height` | `max` | Batas tinggi video yang diunduh. Periksa resolusi aktual sebelum mengisi koordinat manual. |
| `--cleanup-source` | Nonaktif | Hapus video unduhan, subtitle sumber, dan audio sementara setelah semua klip terpilih tersimpan, sebelum mengunduh video berikutnya. |
| `--render-height` | `1080` | Menghasilkan 1080×1920 pada rasio 9:16. Pilih `source` agar sisi pendek mengikuti tinggi video sumber. |
| `--no-hook`, `--no-broll`, `--no-bgm`, `--no-subs` | Nonaktif | Lewati cuplikan pembuka, B-roll, musik latar, atau subtitle. Setiap opsi bisa dipakai sendiri. |
| `--dev-mode` | Nonaktif | Simpan pratinjau deteksi saja sebagai `*_dev_mode_ready.mp4` (1920×1080). |
| `--dev-mode-with-output` | Nonaktif | Simpan klip vertikal dan pratinjau `*_dev_mode_ready.mp4` sebagai dua berkas terpisah. |
| `--dev-mode-with-output-merge` | Nonaktif | Simpan satu video `*_dev_mode_merge_ready.mp4` berisi pratinjau dan hasil akhir berdampingan (2648×1220). |

Pilih maksimal satu opsi dev mode. Gaming Split tidak bisa digabung dengan `--split-screen`, `--dynamic-split` atau `--camera-switch`. Jalankan `python main.py --help` untuk melihat opsi audio, subtitle, dan ekspor lainnya.

## Kaggle, Studio, dan Python

- **Kaggle** — buka [notebook Gaming Split berbahasa Inggris](../notebooks/opensource-clipping-gaming.ipynb). Untuk uji cepat, sisakan satu URL dan atur `CLIPS_PER_VIDEO = 1`. Pengaturan bawaan memakai MediaPipe, tinggi webcam otomatis, dan `CHUNK_TRANSCRIPT = "auto"`. Atur Kaggle Secrets di bagian 2. Aktifkan `RETRY_FAILED_BATCH` hanya jika manifest dan video dari batch sebelumnya masih tersedia.
  Notebook mengaktifkan `CLEANUP_SOURCE = True` secara bawaan. Jika render gagal, hanya selesai sebagian, atau tidak menghasilkan klip, video sumber tetap disimpan. Mode percobaan ulang juga mempertahankan file yang dipakai kembali. Atur `CLEANUP_SOURCE = False` untuk menyimpan semua unduhan.
  Isi `GAME_CROP` dengan `"1:1"` atau `"3:4"`. Saat `AUTO_FACECAM_HEIGHT = False`, `TOP_RATIO = 0.35` berarti 35/65 dan `0.50` berarti 50/50. Pilih `DEV_MODE = "off"`, `"preview"`, `"both"` atau `"merge"`.
- **Web Studio** — pilih **Rasio Aspek → 9:16 · Gaming Split**. Di **Managed Studio**, pilih **9:16 → Tata letak → Gaming Split**. Kosongkan area webcam untuk deteksi otomatis. Pilih tinggi otomatis atau masukkan persentase manual seperti `50`.
- **Python** — gunakan `layout="gaming-split"`, `facecam_roi="auto"`, `auto_facecam_height=True`, dan `game_crop="1:1"` pada `ClipRequest`. Atur `auto_facecam_height=False` untuk memakai `top_ratio`.
