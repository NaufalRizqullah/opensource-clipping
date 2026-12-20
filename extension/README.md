# Integrasi OpenSource Clipping

Import `clipping` untuk memproses video. Pilih satu extension sesuai kebutuhan. Kedua uploader membaca `render_manifest.json` yang sudah ada. Import paket tidak menjalankan render, upload, atau server.

| Integrasi | Lokasi implementasi | Perintah dari root |
| --- | --- | --- |
| Facebook Reels | [uploader/facebook](uploader/facebook/) | `python scripts/run_fb_upload.py --help` |
| YouTube | [uploader/youtube](uploader/youtube/) | `python scripts/run_upload.py --help` |
| YouTube Tracker | [other/youtube_tracker](other/youtube_tracker/README.md) | `python extension/other/youtube_tracker/server.py` |
| Starwish | [agent/starwish](agent/starwish/README.md) | `python extension/agent/starwish/prepare_core.py --help` |

## Migrasi dari folder lama

Ubah path skrip yang diawali `starwish/`, `youtube_uploader/` atau `youtube_tracker/` sesuai tabel. Utilitas token dan penjadwalan YouTube sekarang ada di `extension/uploader/youtube/`. Launcher di `scripts/` tetap sama. Wheel core hanya berisi mesin clipping dan CLI. Gunakan checkout untuk menjalankan extension.

Untuk proyek yang masih memakai import `starwish`, `facebook_uploader`, `youtube_uploader` atau `youtube_tracker`, sertakan root repository dan `extension/compat/` di jalur import Python. Contoh berikut berlaku untuk sesi PowerShell di root checkout.

```powershell
$env:PYTHONPATH = "$PWD;$PWD/extension/compat;$env:PYTHONPATH"
python -c "from youtube_uploader import upload_manifest_to_youtube"
```

Di Linux atau macOS, gunakan `export PYTHONPATH="$PWD:$PWD/extension/compat:$PYTHONPATH"`. Opsi ini hanya untuk import. Perintah lama yang langsung menunjuk file di root perlu diperbarui. Untuk kode baru, gunakan import dari `extension` seperti contoh berikut.

## Membaca hasil

```python
from extension.uploader.youtube.uploader import get_upload_candidates, load_json_file

rows = load_json_file("outputs/render_manifest.json", default=[])
for row in get_upload_candidates(rows):
    print(row["rank"], row["video_path"])
```

Gunakan `from extension.uploader.youtube import upload_manifest_to_youtube` atau `from extension.uploader.facebook import upload_manifest_to_facebook` untuk mengunggah. Jalankan perintah bantuan berikut dari root repository untuk memeriksa opsi tanpa login.

```sh
python scripts/run_upload.py --help
python scripts/run_fb_upload.py --help
python extension/uploader/youtube/reschedule_youtube.py --help
```

Path relatif mengikuti folder tempat perintah dijalankan. Untuk mengulang unggahan YouTube yang gagal, pilih `render_manifest_uploaded.json` sebagai input. Facebook otomatis membaca `render_manifest_fb_uploaded.json` jika tersedia. Jangan mencampur status kedua platform atau menggunakan file status job lain. Opsi `--test-mode` pada launcher tetap mengunggah satu video sungguhan jika dijalankan dengan kredensial.

## Tracker dan Starwish

[Adapter Starwish](agent/starwish/ADAPTER.md) menjelaskan kontrak Python v1, penanganan klip di ZIP dan cara membandingkan profil paket secara offline.

- `python extension/other/youtube_tracker/server.py` membuka Tracker di `127.0.0.1:8765`. Jika `youtube_tracker/youtube_tracker.sqlite3` sudah ada di root, Tracker tetap membukanya. Instalasi baru memakai `extension/other/youtube_tracker/data/youtube_tracker.sqlite3`. Folder lama tidak dibuat ulang.
- Jalankan `python extension/agent/starwish/prepare_core.py --output ../osc-full` untuk membuat paket utama di folder baru. Arahkan perintah Starwish ke folder hasil build. Jika memakai sumber secara langsung, lokasi manifest sekarang `extension/agent/starwish/opensource-clipping/agent.yaml`. Lihat [panduan agen](agent/starwish/README.md) untuk profil manual dan provider.

## Tes offline

```sh
python -m pytest -q -m "not local_llm" tests/test_extension_compatibility.py tests/test_tracker_migration.py tests/test_upload_launchers.py
```

Tes memakai API tiruan, file sementara, dan salinan SQLite sintetis. Tidak dibutuhkan akun platform atau LLM lokal.
