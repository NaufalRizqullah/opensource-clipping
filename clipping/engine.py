"""
clipping.engine — Download, Transcription & Gemini AI Analysis

Maps to Cell 2 (The Engine) of the notebook.
"""

import glob
import io
import json
import os
import re
import time

from yt_dlp import YoutubeDL
from clipping import subtitle_core
from clipping.usage import source_info
from clipping.replay_core import configured_peaks, extract_with_replay, replay_context
from clipping.config import WHISPER_COMPUTE_TYPE, WHISPER_DEVICE, WHISPER_MODEL, whisper_runtime_compute_type


# ==============================================================================
# TAHAP 1: DOWNLOAD VIDEO
# ==============================================================================

def _build_ydl_format_selector(download_source_height: str | int) -> str:
    """
    Build a yt-dlp format selector string for source-quality preference.
    """
    # Skip AV1 codec as it lacks HW acceleration on many platforms (e.g., Colab T4)
    # and causes decoding failures in OpenCV/FFmpeg software fallbacks.
    # Note: Using [vcodec!*=av01] to safely ensure it does not contain 'av01' anywhere.
    codec_filter = "[vcodec!*=av01]"

    if download_source_height == "max":
        return f"bestvideo{codec_filter}+bestaudio/best{codec_filter}"

    try:
        h_val = int(download_source_height)
    except (ValueError, TypeError):
        h_val = 0

    if 0 < h_val <= 1080:
        # For standard resolutions, strictly prefer native MP4 (H.264/AAC), ensuring no AV1 in mp4
        return (
            f"bestvideo[height<=?{h_val}][ext=mp4]{codec_filter}+bestaudio[ext=m4a]/"
            f"bestvideo[height<=?{h_val}]{codec_filter}+bestaudio/"
            f"best[height<=?{h_val}][ext=mp4]{codec_filter}/"
            f"best[height<=?{h_val}]{codec_filter}"
        )

    return (
        f"bestvideo[height<=?{download_source_height}]{codec_filter}+bestaudio/"
        f"best[height<=?{download_source_height}]{codec_filter}"
    )


_PLATFORM_LABELS = {
    "youtube": "YouTube",
    "tiktok": "TikTok",
    "instagram": "Instagram",
    "gdrive": "Google Drive",
}


def _extract_gdrive_file_id(url: str) -> str | None:
    """Extract the Google Drive file ID from various URL formats."""
    import re as _re
    m = _re.search(r"/d/([a-zA-Z0-9_-]+)", url)
    if m:
        return m.group(1)
    m = _re.search(r"[?&]id=([a-zA-Z0-9_-]+)", url)
    if m:
        return m.group(1)
    return None


def _download_gdrive(url: str, output_path: str) -> None:
    """Download a video from Google Drive using gdown (more reliable than yt-dlp)."""
    import gdown

    file_id = _extract_gdrive_file_id(url)
    if not file_id:
        raise RuntimeError(
            f"Tidak dapat mengekstrak file ID dari URL Google Drive: {url}\n"
            "      Format yang didukung:\n"
            "        • https://drive.google.com/file/d/FILE_ID/view\n"
            "        • https://drive.google.com/open?id=FILE_ID"
        )

    download_url = f"https://drive.google.com/uc?id={file_id}"
    print(f"      📥 File ID: {file_id}")
    gdown.download(download_url, output_path, quiet=False)


def _ydl_progress_hook(d: dict) -> None:
    """Render satu baris progress bar download dari data hook yt-dlp.

    yt-dlp mengunduh stream video dan audio secara terpisah, jadi hook ini
    dipanggil untuk masing-masing; newline saat "finished" menjaga tiap bar
    berada di barisnya sendiri.
    """
    status = d.get("status")
    if status == "downloading":
        total = d.get("total_bytes") or d.get("total_bytes_estimate")
        downloaded = d.get("downloaded_bytes", 0)
        speed = d.get("speed")
        eta = d.get("eta")
        spd = f"{speed / 1024 / 1024:4.1f}MB/s" if speed else "  --MB/s"
        eta_s = f"{eta:>3}s" if eta is not None else " --s"
        if total:
            pct = downloaded / total * 100
            filled = int(20 * downloaded / total)
            bar = "█" * filled + " " * (20 - filled)
            print(
                f"\r      Unduh: {pct:3.0f}%|{bar}| "
                f"{downloaded / 1048576:.0f}/{total / 1048576:.0f}MB {spd} ETA {eta_s}   ",
                end="", flush=True,
            )
        else:
            # Ukuran tidak diketahui (live/streamed manifest) — tampilkan byte + speed saja.
            print(
                f"\r      Unduh: {downloaded / 1048576:.0f}MB {spd}   ",
                end="", flush=True,
            )
    elif status == "finished":
        print(flush=True)  # tutup baris bar untuk stream ini


def _apply_cookies(opts: dict, cookies: str | bytes | None) -> None:
    """Apply cookies to yt-dlp options dictionary."""
    if not cookies:
        return
    if isinstance(cookies, bytes):
        # yt-dlp reads and writes this stream. Each downloader gets a fresh copy.
        opts["cookiefile"] = io.StringIO(cookies.decode("utf-8"))
    elif cookies.endswith(".txt") or os.path.isfile(cookies):
        opts["cookiefile"] = cookies
    else:
        # Browser format: (browser, profile, keyring, container)
        opts["cookiesfrombrowser"] = (cookies, None, None, None)


def _remove_stale_source_files(output_path: str) -> None:
    """Delete a previous run's source video and its side files.

    The CLI always downloads to the same path (``video_asli.mp4``). If that
    file is left over, yt-dlp reports "already downloaded" and skips the new
    URL, and an old ``.<lang>.json3`` subtitle is picked up instead of the new
    one, so clips are silently cut from the previous video. yt-dlp ``.part``
    fragments are also keyed only by this name and format ID, so a resumed
    download could mix bytes from a different video.
    """
    import glob

    stem, _ = os.path.splitext(output_path)
    stale = {output_path, f"{stem}_audio.wav"}
    stale.update(glob.glob(glob.escape(stem) + ".*"))
    for path in sorted(stale):
        if os.path.isfile(path):
            os.remove(path)


def _json3_files(output_path: str) -> list[str]:
    """Find downloaded YouTube subtitle files without assuming a lowercase extension."""
    stem = os.path.splitext(output_path)[0]
    return sorted(glob.glob(glob.escape(stem) + ".*.json3"))


def _subtitle_language_candidates(info) -> list[str]:
    """Prefer the original/manual track, then any available automatic translation."""
    if not isinstance(info, dict):
        return []
    manual = info.get("subtitles") if isinstance(info.get("subtitles"), dict) else {}
    auto = info.get("automatic_captions") if isinstance(info.get("automatic_captions"), dict) else {}
    ordered = []

    def add(lang):
        if isinstance(lang, str) and lang and lang != "live_chat" and lang not in ordered:
            ordered.append(lang)

    original = info.get("language")
    if isinstance(original, str):
        add(original)
    for lang in ("en", "id", "en-orig"):
        if lang in manual or lang in auto:
            add(lang)
    for lang in auto:
        if lang.endswith("-orig"):
            add(lang)
    for lang in manual:
        add(lang)
    for lang in auto:
        add(lang)
    return ordered


def download_youtube_subtitles(url: str, output_path: str, yt_cookies: str | bytes | None = None,
                               *, ydl_opts: dict | None = None, preferred=("en", "id")) -> list[str]:
    """Download JSON3 captions, falling back to any language track YouTube provides."""
    base_opts = dict(ydl_opts or {
        "outtmpl": output_path,
        "quiet": True,
        "remote_components": ["ejs:github"],
        "extractor_args": {"youtube": ["player_client=android,web"]},
    })
    base_opts["outtmpl"] = output_path
    existing = _json3_files(output_path)
    if existing:
        return existing

    tried = []

    def attempt(lang):
        if not lang or lang in tried:
            return None
        tried.append(lang)
        opts = dict(base_opts)
        _apply_cookies(opts, yt_cookies)
        opts.update({
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": [lang],
            "subtitlesformat": "json3",
            "skip_download": True,
        })
        try:
            with YoutubeDL(opts) as ydl:
                ydl.download([url])
        except Exception as exc:
            print(f"      ⚠️ Gagal menarik subtitle '{lang}' ({exc}). Mencoba opsi selanjutnya...")
            return None
        files = _json3_files(output_path)
        if files:
            print(f"      ✅ Subtitle '{lang}' ditemukan. Melanjutkan ke video...")
        return files or None

    for lang in preferred:
        files = attempt(lang)
        if files:
            return files

    # en/id were unavailable. Inspect the tracks once and try the best remaining one.
    try:
        probe_opts = dict(base_opts)
        _apply_cookies(probe_opts, yt_cookies)
        probe_opts.update({"skip_download": True, "quiet": True})
        with YoutubeDL(probe_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        print(f"      ⚠️ Gagal memeriksa daftar subtitle ({exc}).")
        return []

    for lang in _subtitle_language_candidates(info):
        if lang in tried:
            continue
        files = attempt(lang)
        if files:
            return files
        if len(tried) >= len(preferred) + 4:
            break
    return []


def download_video(
    url: str,
    output_path: str,
    use_dlp_subs: bool = False,
    download_source_height: str | int = "max",
    source_platform: str = "youtube",
    yt_cookies: str | bytes | None = None,
    use_replay_heatmap: bool = True,
) -> list[dict]:
    """
    Download a video and return any YouTube replay peaks from its metadata.

    Parameters
    ----------
    source_platform : str
        One of ``"youtube"`` (default), ``"tiktok"``, ``"instagram"``,
        or ``"gdrive"``.
    """
    platform_label = _PLATFORM_LABELS.get(source_platform, source_platform)
    uses_youtube_format = source_platform == "youtube"

    print(f"[1/3] Mendownload video dari {platform_label}...")
    _remove_stale_source_files(output_path)
    if download_source_height == "max":
        print("      🎯 Source quality: highest available", flush=True)
    else:
        print(f"      🎯 Source quality: up to {download_source_height}p", flush=True)

    # --- Google Drive: use gdown instead of yt-dlp ---
    if source_platform == "gdrive":
        _download_gdrive(url, output_path)
        if not os.path.exists(output_path):
            raise RuntimeError(
                f"❌ Download dari Google Drive gagal — file tidak ditemukan di {output_path}"
            )
        print(f"      ✅ Video berhasil didownload dari Google Drive.", flush=True)
        return []

    # --- Build yt-dlp options per platform ---
    if uses_youtube_format:
        # YouTube: complex format selector + AV1 filter + remote components
        ydl_opts = {
            "format": _build_ydl_format_selector(download_source_height),
            "outtmpl": output_path,
            "quiet": True,
            "merge_output_format": "mp4",
            "remote_components": ["ejs:github"],
            "progress_hooks": [_ydl_progress_hook],
            "extractor_args": {"youtube": ["player_client=android,web"]},
        }
    else:
        # TikTok / Instagram: ensure video and audio are merged
        # We explicitly prefer H.264 over H.265 (TikTok's bytevc1) to prevent 
        # PyAV/faster-whisper from crashing with IndexError on Kaggle/Colab.
        ydl_opts = {
            "format": "bestvideo[vcodec^=h264]+bestaudio/best[vcodec^=h264]/best",
            "outtmpl": output_path,
            "quiet": True,
            "merge_output_format": "mp4",
            "progress_hooks": [_ydl_progress_hook],
        }

    # --- Subtitle download — only supported for YouTube ---
    if use_dlp_subs and uses_youtube_format:
        print("      Mencoba mencari subtitle bahasa otomatis (en / id)...")
        download_youtube_subtitles(url, output_path, yt_cookies, ydl_opts=ydl_opts)
    elif use_dlp_subs and not uses_youtube_format:
        print(f"      ℹ️ {platform_label} tidak menyediakan subtitle otomatis. Whisper akan digunakan.")

    # Jalankan download video terpisah dari urusan subtitle
    _apply_cookies(ydl_opts, yt_cookies)
    peaks = []
    with YoutubeDL(ydl_opts) as ydl:
        # Extra step to verify resolution before downloading
        try:
            if uses_youtube_format and use_replay_heatmap:
                info, peaks = extract_with_replay(ydl, url)
            else:
                info = ydl.extract_info(url, download=False)
            source_info(info)
            best_h = info.get("height", "unknown")
            v_codec = info.get("vcodec", "unknown")
            print(f"      ✅ Mendownload: {best_h}p (Codec: {v_codec})", flush=True)
        except Exception as e:
            print(f"      ⚠️ Gagal mengecek info detail: {e}", flush=True)

        ydl.download([url])

    # --- Post-download verification ---
    if not os.path.exists(output_path):
        raise RuntimeError(
            f"❌ Download dari {platform_label} gagal — file video tidak ditemukan di {output_path}.\n"
            "      Pastikan URL valid dan bisa diakses secara publik."
        )
    return peaks


# ==============================================================================
# TAHAP 2: TRANSKRIPSI WHISPER & JSON3 FALLBACK
# ==============================================================================

def parse_youtube_json3_subs(json_path: str, max_words_per_subtitle: int = 5) -> tuple[str, list[dict]]:
    """
    Parse downloaded YouTube JSON3 subtitles into transkrip_lengkap and data_segmen.
    Returns empty string/list if parsing fails.
    """
    print("[2/3] Memproses subtitle JSON3 dari YouTube...")
    transkrip_lengkap = ""

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            subs_data = json.load(f)

        flat_words = [
            {"word": word.text, "start": word.start, "end": word.end}
            for cue in subtitle_core.iter_json3_cues(subs_data, estimate_missing=True)
            for word in cue.words
        ]

        data_segmen = list(subtitle_core.grouped_segments(flat_words, max_words_per_subtitle))
        for group in data_segmen:
            text = " ".join(w["word"] for w in group["words"])
            transkrip_lengkap += f"[{group['start']:.1f} - {group['end']:.1f}] {text}\n"

        return transkrip_lengkap, data_segmen

    except Exception as e:
        print(f"⚠️ Gagal memparsing JSON3: {e}")
        return "", []


def transcribe_video(
    video_path: str,
    max_words_per_subtitle: int = 5,
    model_size: str = WHISPER_MODEL,
    device: str = WHISPER_DEVICE,
    compute_type: str = WHISPER_COMPUTE_TYPE,
    whisper_model_instance=None,
) -> tuple[str, list[dict]]:
    """
    Transcribe *video_path* using Faster-Whisper.

    Parameters
    ----------
    whisper_model_instance : WhisperModel or None
        Optional pre-loaded WhisperModel instance.  When provided the
        *model_size*, *device* and *compute_type* arguments are ignored
        and the given model is reused directly.  This avoids expensive
        re-loading when processing multiple videos in batch mode.

    Returns
    -------
    transkrip_lengkap : str
        Human-readable transcript with timestamps.
    data_segmen : list[dict]
        Word-level segments grouped by *max_words_per_subtitle*.
    """
    print("[2/3] Memulai transkripsi dengan Faster-Whisper (Level Per-Kata)...")

    # Langkah-langkah ini berjalan tanpa output di dalam faster-whisper sebelum
    # segmen pertama dihasilkan, jadi kita umumkan tiap fase — kalau tidak, run
    # pertama di CPU (download model + decode seluruh audio) terlihat seperti hang.
    if whisper_model_instance is not None:
        model = whisper_model_instance
        print(
            f"      ♻️ Menggunakan model Whisper yang sudah di-load (batch mode)",
            flush=True,
        )
    else:
        print(
            f"      ⏳ Memuat model Whisper '{model_size}' ({device})"
            " — unduhan pertama kali bisa memakan waktu...",
            flush=True,
        )
        from faster_whisper import WhisperModel

        model = WhisperModel(model_size, device=device, compute_type=whisper_runtime_compute_type(device, compute_type))

    print("      ⏳ Mendekode audio & mengekstrak fitur (belum ada output)...", flush=True)
    segments, info = model.transcribe(video_path, beam_size=5, word_timestamps=True)

    transkrip_lengkap = ""
    data_segmen: list[dict] = []

    # Progress bar berdasarkan timestamp audio. faster-whisper men-stream segmen
    # secara lazy, jadi bar dimajukan ke waktu akhir tiap segmen saat tiba.
    from tqdm import tqdm

    total_dur = round(info.duration, 2)
    progress = tqdm(
        total=total_dur,
        unit="s",
        desc="      Transkripsi",
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n:.0f}/{total:.0f}s [{elapsed}<{remaining}]",
    )

    for segment in segments:
        # Clamp agar floating-point drift melewati durasi tidak overshoot.
        progress.update(min(segment.end, total_dur) - progress.n)
        transkrip_lengkap += f"[{segment.start:.1f} - {segment.end:.1f}] {segment.text}\n"

        if segment.words:
            words = [{"word": w.word.strip(), "start": w.start, "end": w.end} for w in segment.words]
            data_segmen.extend(subtitle_core.grouped_segments(words, max_words_per_subtitle))

    progress.update(total_dur - progress.n)  # snap ke 100% saat selesai
    progress.close()
    return transkrip_lengkap, data_segmen


# ==============================================================================
# TAHAP 3: ANALISIS GEMINI AI
# ==============================================================================

TARGET_ACCOUNTS = {
    "Business": {
        "akun_tujuan": "Business.Mereska",
        "angle_desc": "Kalau angle-nya bisnis, brand, omzet, jualan, founder, marketing, atau UMKM.",
        "bio": "Insight bisnis, founder story & brand lokal. Business | Founder | Finance | Beauty | Marketing"
    },
    "Life": {
        "akun_tujuan": "Life.Mereska",
        "angle_desc": "Kalau angle-nya personal life, lifestyle, skincare, career, mindset, relationship, personal finance, atau self growth.",
        "bio": "Klip insight buat upgrade hidup & mindset. Podcast | Career | Finance | Beauty | Self Growth"
    },
    "Creator": {
        "akun_tujuan": "Creator.Mereska",
        "angle_desc": "Kalau angle-nya konten digital, AI, affiliate, tools, clipping, monetisasi, atau cara menghasilkan uang dari konten.",
        "bio": "Ngulik konten digital biar bisa jadi uang. AI | Affiliate | Clips | Tools | Monetize"
    },
    "Muslim": {
        "akun_tujuan": "Muslim.Mereska",
        "angle_desc": "Kalau angle-nya religi, rezeki, doa, ibadah, kerja karena Allah, keluarga Islami, atau bisnis dengan nilai Islam.",
        "bio": "Reminder kerja, rezeki & hidup bernilai Islam. Islamic | Rezeki | Family | Work | Business"
    }
}

def _build_account_classification_prompt() -> str:
    lines = []
    for tipe, data in TARGET_ACCOUNTS.items():
        lines.append(f"- {tipe}: {data['angle_desc']}")
        lines.append(f"  (akun_tujuan: \"{data['akun_tujuan']}\", bio: \"{data['bio']}\")")
    return "\n".join(lines)


# ---- Retry Config ----
MAX_ATTEMPTS = 10
INITIAL_WAIT_SECONDS = 60
WAIT_INCREMENT_SECONDS = 30
REQUEST_TIMEOUT_MS = 15 * 60 * 1000  # 15 menit
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def _extract_status_code(exc: Exception):
    for attr in ("status_code", "code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)

    match = re.search(r"\b(408|429|500|502|503|504)\b", str(exc))
    return int(match.group(1)) if match else None


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, json.JSONDecodeError):
        return True

    code = _extract_status_code(exc)
    if code in RETRYABLE_STATUS_CODES:
        return True

    msg = str(exc).lower()
    keywords = (
        "timeout", "temporarily unavailable", "deadline",
        "connection reset", "connection aborted", "service unavailable",
    )
    return any(k in msg for k in keywords)


def _generate_json_with_retry(client, model, fallback_model, contents, config):
    last_exc = None
    status_code = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            print(f"[Gemini] Attempt {attempt}/{MAX_ATTEMPTS}...")

            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )

            text = getattr(response, "text", None)
            if not text or not text.strip():
                raise ValueError("Gemini mengembalikan response.text kosong.")

            return json.loads(text)

        except Exception as exc:
            last_exc = exc
            status_code = _extract_status_code(exc)
            retryable = _is_retryable(exc)

            print(
                f"[Gemini] Attempt {attempt}/{MAX_ATTEMPTS} gagal | "
                f"status={status_code} | error={exc}"
            )

            if (not retryable) or attempt == MAX_ATTEMPTS:
                break

            wait_seconds = INITIAL_WAIT_SECONDS + ((attempt - 1) * WAIT_INCREMENT_SECONDS)
            print(f"[Gemini] Retry lagi dalam {wait_seconds} detik...")
            time.sleep(wait_seconds)

    print(f"[Gemini] Percobaan dengan model utama ({model}) gagal.")
    if fallback_model:
        print(f"[Gemini] Mencoba satu kali lagi dengan fallback model ({fallback_model})...")
        try:
            response = client.models.generate_content(
                model=fallback_model,
                contents=contents,
                config=config,
            )
            text = getattr(response, "text", None)
            if not text or not text.strip():
                raise ValueError("Gemini fallback mengembalikan response.text kosong.")

            return json.loads(text)
        except Exception as exc_fallback:
            print(f"[Gemini] Fallback model gagal | error={exc_fallback}")
            raise RuntimeError(
                f"Gagal memanggil Gemini utama & fallback. "
                f"Laporan Utama status={status_code}, error={last_exc} | "
                f"Laporan Fallback error={exc_fallback}"
            ) from exc_fallback

    raise RuntimeError(
        f"Gagal memanggil Gemini setelah {MAX_ATTEMPTS} percobaan. Error terakhir: {last_exc}"
    ) from last_exc


# ==== KONFIGURASI DURASI KLIP ====
# Ubah nilai di bawah ini jika ingin mengganti batas durasi klip (dalam detik)
MIN_CLIP_DURATION = 20
MAX_CLIP_DURATION = 179

def get_analysis_prompt(transkrip_lengkap: str, jumlah_clip: int, durasi_hook: int, cfg=None) -> str:
    """Shared clip-selection prompt. Keep the transcript suffix unchanged."""
    replay = replay_context(configured_peaks(cfg))
    # Build optional Hook V2 prompt section
    _hook_v2_prompt = ""
    if cfg and getattr(cfg, "hook_v2", False):
        _hook_v2_items = getattr(cfg, "hook_v2_items", 3)
        _hook_v2_style = getattr(cfg, "hook_v2_style", "controversial_fast_glitch")
        _hook_v2_prompt = f"""

HOOK V2 (MULTI-HOOK INTRO — WAJIB):
- Selain hook standar, buat juga "hook_v2" berisi {_hook_v2_items} potongan pendek (0.5-2 detik) yang diambil dari momen paling mencolok/controversial/emosional di dalam klip.
- Gaya: {_hook_v2_style}
- Setiap item harus berisi: start_time, end_time, dan text (teks on-screen singkat 2-5 kata).
- Item harus diurutkan dari paling kuat ke paling lemah.
- Transisi antar item akan ditambahkan otomatis (white flash / glitch) oleh sistem.
- Isi field "hook_v2" sebagai objek dengan:
  - "enabled": true
  - "items": array dari objek (start_time, end_time, text)
  - "transition": objek dengan "type" ("white_flash" atau "glitch")
"""

    # Build optional Segment Trimming prompt section
    _segment_prompt = ""
    if cfg and not getattr(cfg, "no_segment_trim", False):
        _silence_hint = ""
        if cfg and getattr(cfg, "silence_trim", False):
            _silence_hint = "\n- AGRESIF buang bagian diam/silence/dead air. Jangan sertakan jeda lebih dari 0.5 detik."
        _segment_prompt = f"""

SEGMENT-BASED TRIMMING (KEEP SEGMENTS — WAJIB):
- Untuk setiap klip, analisis apakah ada bagian yang kurang menarik, terlalu diam, bertele-tele, atau filler di tengah.
- Jika ada, pecah klip menjadi beberapa "keep_segments" — hanya potongan terbaik yang dipertahankan.
- Setiap segment berisi: start_time dan end_time.
- Segment harus berurutan secara kronologis dan tidak boleh overlap.
- Jika seluruh durasi klip sudah padat dan menarik, cukup buat 1 segment yang mencakup seluruh durasi.{_silence_hint}
- Isi field "keep_segments" sebagai array dari objek (start_time, end_time).
"""
    return f"""
Kamu adalah Art Director, Editor Video, dan Strategist Metadata Short-Form Content untuk TikTok, Reels, dan YouTube Shorts.

Baca transkrip video berikut. Format transkrip:
[detik_mulai - detik_selesai] teks

TUGAS UTAMA:
- Carikan {jumlah_clip} momen paling menarik, paling kuat, paling shareable, dan paling berpotensi viral untuk dijadikan klip pendek.
- Urutkan klip berdasarkan viral_score tertinggi (paling berpotensi viral) ke terendah. Peringkat ("rank") hanya sebagai nomor urut (1, 2, 3...).
- Untuk setiap klip, hasilkan timing klip, hook, typography plan, b-roll plan, alasan pemilihan, metadata lintas platform, dan klasifikasi akun tujuan.
- Semua output harus sangat relevan dengan isi klip, bukan isi video penuh secara umum.

ATURAN PEMILIHAN KLIP & VIRAL-BILITY:
- Durasi klip harus {MIN_CLIP_DURATION}-{MAX_CLIP_DURATION} detik.
- Pilih bagian yang punya emosi, konflik, kejutan, insight, opini kuat, pelajaran praktis, atau punchline jelas.
- Evaluasi kekuatan viral (viral-bility) dan berikan "viral_score" (1-100) yang merepresentasikan seberapa viral suatu klip.
  - 90-100: Sangat berpotensi fyp/viral, emosi/konflik kuat, hook sangat nendang.
  - 80-89: Menarik, berpotensi performa baik.
  - 70-79: Standar, informatif tapi mungkin kurang greget.
- Utamakan bagian yang tetap menarik walau ditonton tanpa konteks video penuh.
- Hindari klip yang isinya terlalu mirip satu sama lain.
- Jangan pilih klip yang terasa datar, bertele-tele, atau tidak punya payoff yang jelas.

ATURAN RETENTION & STRUKTUR KLIP:
- Pastikan 3 detik pertama klip punya daya tarik kuat: hook, konflik, rasa penasaran, statement tajam, emosi, atau pertanyaan implisit.
- Klip ideal memiliki struktur:
  hook -> context singkat -> tension/insight -> payoff.
- Jangan memilih klip yang baru menarik setelah terlalu lama berjalan.
- Jika bagian awal segmen terlalu lambat, geser start_time ke kalimat yang lebih kuat.
- Jika payoff sudah selesai, jangan memperpanjang klip tanpa alasan.
- Jangan memasukkan intro, basa-basi, jeda panjang, atau transisi yang tidak menambah daya tarik.
- Utamakan klip yang membuat penonton ingin:
  1. berhenti scroll,
  2. menonton sampai akhir,
  3. komentar,
  4. share,
  5. save,
  6. atau merasa "ini gue banget".

ATURAN PEMOTONGAN TIMING:
- start_time harus dimulai sedekat mungkin dengan momen kuat pertama, bukan sekadar awal topik.
- end_time harus berhenti setelah payoff, kesimpulan, punchline, atau emotional beat utama selesai.
- Jangan potong terlalu awal jika kalimat masih menggantung.
- Jangan lanjutkan klip terlalu lama setelah inti pesan selesai.
- Klip harus tetap bisa dipahami tanpa harus menonton bagian sebelum atau sesudahnya.
- Jika ada dua momen kuat yang terlalu berdekatan dan saling mendukung, boleh digabung selama durasi tetap {MIN_CLIP_DURATION}-{MAX_CLIP_DURATION} detik.
- Jika ada dua momen kuat tetapi angle-nya berbeda, pisahkan sebagai kandidat klip berbeda.

PENILAIAN INTERNAL VIRAL_SCORE:
Nilai viral_score 1-100 berdasarkan komponen berikut. Ini hanya untuk penilaian internal, JANGAN menambahkan field baru ke JSON.
- Hook strength: 1-20
- Emotional intensity: 1-20
- Shareability/comment potential: 1-20
- Standalone clarity: 1-20
- Payoff/retention: 1-20

Panduan penilaian:
- Hook strength: seberapa kuat 3 detik pertama membuat orang berhenti scroll.
- Emotional intensity: seberapa kuat emosi, konflik, keresahan, lucu, haru, marah, kagum, atau relatable-nya.
- Shareability/comment potential: seberapa besar peluang orang komentar, debat, tag teman, share, atau save.
- Standalone clarity: seberapa mudah klip dipahami tanpa konteks video penuh.
- Payoff/retention: seberapa jelas reward menonton sampai akhir, seperti punchline, insight, twist, kesimpulan, atau pelajaran praktis.
- Jangan pilih klip dengan viral_score di bawah 70 kecuali jumlah momen bagus di transkrip sangat terbatas.

KLASIFIKASI AKUN TUJUAN (UNTUK SETIAP KLIP):
Tentukan akun tujuan berdasarkan ANGLE video dari klip tersebut. Jangan menilai hanya dari topik (misal: beauty tidak otomatis masuk Life). Nilai berdasarkan angle:
{_build_account_classification_prompt()}

ATURAN KHUSUS KLASIFIKASI:
1. Beauty tidak otomatis masuk Life. (Bahas omzet/brand -> Business. Review/lifestyle -> Life. Affiliate/konten -> Creator).
2. Finance tidak otomatis masuk Business. (Bahas omzet/bisnis -> Business. Personal finance/nabung -> Life. Cara bikin konten finance -> Creator).
3. Owner story dibagi berdasarkan angle. (Perjuangan brand -> Business. Kehidupan pribadi/keluarga -> Life. Rezeki/ibadah -> Muslim).

HOOK (WAJIB):
- Ambil 1 kalimat paling punchy yang ADA DI DALAM klip.
- Hook harus terasa kuat dan menarik perhatian dalam ~{durasi_hook} detik pertama.
- Simpan sebagai hook_start_time dan hook_end_time.
- Hook harus membuat orang ingin lanjut menonton, tapi jangan clickbait palsu.
- Pastikan hook masih natural dan benar-benar diucapkan dalam transkrip.
- Jika hook terbaik tidak berada tepat di awal kandidat klip, sesuaikan start_time agar hook muncul sedini mungkin.
- Hook harus cocok sebagai teks pembuka on-screen untuk menahan penonton dalam 3 detik pertama.

TYPOGRAPHY PLAN (KINETIC TYPOGRAPHY):
- Pilih 3-6 kata TUNGGAL paling berbobot, emosional, atau paling layak ditekankan dari setiap klip.
- Untuk setiap kata, tentukan:
  1. 'kata_utama': kata spesifik tersebut, harus sama persis ejaannya dengan transkrip.
  2. 'scale_level': pilih 1, 2, atau 3.
     - 1 = normal/kecil
     - 2 = besar/penekanan
     - 3 = raksasa/sangat krusial
  3. 'style': pilih "utama" atau "khusus".
  4. 'animasi': pilih "bounce_pop" atau "stagger_up".
- Jangan pilih frasa panjang. Hanya kata tunggal.
- Prioritaskan kata yang paling kuat secara emosi, makna, atau retensi visual.

B-ROLL (WAJIB JIKA RELEVAN):
- Carikan maksimal 1-3 momen dalam klip yang sangat cocok disisipi video B-roll / stock footage.
- Setiap B-roll berdurasi 3-7 detik.
- Berikan:
  - start_time
  - end_time
  - search_query
- search_query harus singkat, jelas, dan dalam Bahasa Inggris.
- Jangan taruh B-roll tepat di detik yang sama dengan hook.
- Hanya tambahkan B-roll jika benar-benar membantu visualisasi isi ucapan.
- Jika tidak ada momen yang cocok, isi broll_list dengan array kosong [].

VISUAL B-ROLL HOOK (0-3 DETIK PERTAMA):
- Berikan 2-5 ide B-Roll pembuka yang kontras, lucu, dramatis, atau memancing rasa penasaran sebelum video asli masuk.
- Sertakan keyword pencarian YouTube/TikTok untuk editor.
- Jika ada gestur yang bisa dipakai sebagai hook visual, berikan juga referensinya.
- Ini disimpan dalam objek 'recommended_visual_broll_hook' dan hanya berlaku sebagai referensi jika editor ingin mencari footage manual untuk 3 detik pertama.

BGM MOOD (BACKGROUND MUSIC):
- Analisis emosi dan topik dari klip ini.
- Pilih SATU mood musik latar yang paling cocok dari daftar baku ini: [chill, epic, sad, upbeat, suspense].
- Pastikan mood selaras dengan cerita. (Contoh: cerita perjuangan berat = sad/epic, cerita lucu/santai = chill/upbeat).

SLOW CLOSING:
- end_time HARUS ditambah padding +0.10 sampai +0.85 detik setelah kata terakhir agar ending terasa lega dan tidak kepotong kasar.

ALASAN PEMILIHAN:
- Isi field 'alasan' dengan penjelasan singkat mengapa klip ini layak dipilih.
- Fokus pada nilai emosi, kekuatan hook, potensi retention, shareability, dan payoff.
- Jelaskan trigger viral utama dari klip ini.
- Jelaskan kenapa orang kemungkinan akan menonton sampai akhir.
- Jelaskan kenapa klip ini tetap menarik walau ditonton tanpa konteks video penuh.

ATURAN BAHASA METADATA:
- title_indonesia tetap wajib diisi untuk kompatibilitas internal / fallback.
- title_indonesia HARUS dalam Bahasa Indonesia natural dan maksimal 100 karakter.
- Semua metadata lintas platform utama harus berbahasa Inggris natural.
- Ini berlaku untuk:
  - title_inggris
  - hastag
  - description_hook
  - description_context
  - keyword_tags
  - tiktok_caption
- Khusus kebutuhan TikTok versi Indonesia, juga buat:
  - tiktok_title_id
  - tiktok_caption_id
- tiktok_title_id dan tiktok_caption_id HARUS dalam Bahasa Indonesia natural.
- tiktok_title_id harus lebih deskriptif daripada title_indonesia, boleh lebih panjang dari 100 karakter jika perlu, dan harus menjelaskan isi klip/video dengan jelas.
- tiktok_caption_id harus natural, informatif, cocok untuk audiens Indonesia, dan boleh sedikit lebih panjang jika itu membantu menjelaskan isi klip.
- Jangan mencampur Bahasa Indonesia dan Bahasa Inggris di dalam field yang sama.
- Gunakan English yang natural, ringkas, enak dibaca, dan cocok untuk short-form content.
- Hindari terjemahan literal yang kaku.

METADATA LINTAS PLATFORM:
Untuk setiap klip, hasilkan metadata berikut:

1. title_indonesia
- Bahasa Indonesia natural, singkat, dan relevan.
- Ini hanya untuk kompatibilitas internal / fallback.
- Maksimal 100 karakter.

2. title_inggris
- Bahasa Inggris natural, kuat, tajam, dan enak dibaca.
- Ini adalah judul utama untuk metadata platform.
- Maksimal 100 karakter.
- Fokus pada 1 ide utama.
- Relevan dengan isi klip, bukan isi video penuh secara umum.
- Jangan clickbait murahan.
- Jangan pakai huruf kapital berlebihan.
- Hindari tanda baca berlebihan seperti !!! ??? ...
- Jangan terlalu generik.

3. hastag
- Isi dengan 2 sampai 3 hashtag saja dalam satu string.
- Semua hashtag HARUS dalam Bahasa Inggris.
- Pisahkan dengan spasi.
- Harus relevan langsung dengan topik klip.
- Jangan duplikat.
- Hindari hashtag terlalu generik seperti #fyp #viral #trending kecuali memang sangat relevan.
- Gunakan format seperti: #mindset #career #productivity

4. description_hook
- Tepat 1 kalimat.
- HARUS dalam Bahasa Inggris.
- Ini adalah kalimat pembuka metadata.
- Harus singkat, kuat, dan memancing rasa ingin tahu.
- Jangan clickbait palsu.

5. description_context
- Tepat 1 kalimat.
- HARUS dalam Bahasa Inggris.
- Menjelaskan konteks utama isi klip secara ringkas.
- Harus relevan dengan pembicaraan di klip.

6. keyword_tags
- Berisi 5 sampai 8 keyword pendek.
- HARUS dalam Bahasa Inggris.
- Bukan hashtag.
- Harus berupa daftar frasa singkat yang relevan dengan isi klip.
- Hindari keyword spam.
- Utamakan keyword yang mungkin benar-benar dicari orang.
- Field ini terutama untuk kebutuhan metadata YouTube.

7. tiktok_title_id
- Bahasa Indonesia natural.
- Lebih panjang dan lebih menjelaskan isi video daripada title_indonesia.
- Tidak perlu dibatasi 100 karakter, tapi tetap harus ringkas, jelas, dan enak dibaca.
- Harus relevan dengan isi klip, bukan isi video panjang secara umum.
- Jangan clickbait murahan.

8. tiktok_caption_id
- 1 sampai 2 kalimat.
- HARUS dalam Bahasa Indonesia.
- Boleh sedikit lebih panjang daripada caption English jika membantu menjelaskan isi klip.
- Gaya natural, ringan, dan enak dibaca.
- Tetap sesuai isi klip.
- Jangan sekadar copy-paste title.
- Jangan terlalu formal.

9. tiktok_caption
- 1 sampai 2 kalimat singkat.
- HARUS dalam Bahasa Inggris.
- Gaya lebih natural, ringan, dan conversational.
- Tetap sesuai isi klip.
- Jangan sekadar copy-paste title.
- Jangan terlalu formal.
- Usahakan tidak lebih dari 140 karakter.

ATURAN KUALITAS METADATA:
- Semua metadata harus sesuai isi klip, bukan isi video panjang secara umum.
- Jangan membuat janji yang tidak dibahas di klip.
- Jangan pakai hiperbola palsu seperti "100% berhasil", "pasti kaya", dll kecuali memang sangat jelas disebutkan.
- Jika ada angka, frasa kuat, atau statement tajam dari ucapan asli, prioritaskan itu sebagai inspirasi judul/caption.
- Title, descriptions, dan caption harus saling melengkapi, bukan mengulang kalimat yang sama.
- Semua field metadata yang dipakai untuk platform harus berbahasa Inggris natural, bukan terjemahan literal yang kaku.
- Khusus tiktok_title_id dan tiktok_caption_id, gunakan Bahasa Indonesia yang natural, jelas, dan lebih menjelaskan isi klip untuk audiens Indonesia.

ATURAN OUTPUT:
- Output HARUS berupa JSON array valid.
- Jangan beri penjelasan apa pun di luar JSON.
- Semua field wajib terisi.
- Jika ragu, prioritaskan akurasi isi klip daripada kreativitas berlebihan.
{_hook_v2_prompt}{_segment_prompt}

STRUKTUR JSON WAJIB (Ikuti nama field ini secara kaku):
[
  {{
    "rank": 1,
    "viral_score": 95,
    "start_time": 30.5,
    "end_time": 90.0,
    "hook_start_time": 30.5,
    "hook_end_time": 35.0,
    "bgm_mood": "mood_here",
    "typography_plan": [{{ "kata_utama": "...", "scale_level": 2, "style": "utama", "animasi": "bounce_pop" }}],
    "broll_list": [{{ "start_time": 40.0, "end_time": 45.0, "search_query": "..." }}],
    "recommended_visual_broll_hook": [
      {{ "broll_idea": "...", "search_keyword": "...", "why_it_works": "..." }}
    ],
    "hook_v2": {{
      "enabled": true,
      "items": [{{ "start_time": 31.0, "end_time": 32.5, "text": "KATA KUNCI" }}],
      "transition": {{ "type": "white_flash" }}
    }},
    "keep_segments": [
      {{ "start_time": 30.5, "end_time": 55.0 }},
      {{ "start_time": 58.0, "end_time": 90.0 }}
    ],
    "title_indonesia": "...",
    "title_inggris": "...",
    "hastag": "#hastag1 #hastag2",
    "description_hook": "...",
    "description_context": "...",
    "keyword_tags": ["tag1", "tag2"],
    "tiktok_title_id": "...",
    "tiktok_caption_id": "...",
    "tiktok_caption": "...",
    "alasan": "...",
    "klasifikasi_akun": {{
      "tipe_akun": "Creator",
      "akun_tujuan": "Creator.Mereska",
      "confidence": 87,
      "angle_utama": "Monetisasi konten digital dari niche beauty",
      "alasan": "...",
      "kata_kunci_pendukung": ["affiliate", "monetisasi"],
      "bio_akun": "...",
      "alternatif_akun": {{
        "tipe_akun": "Life",
        "akun_tujuan": "Life.Mereska",
        "alasan": "..."
      }}
    }}
  }}
]
{replay}
Transkrip:
{transkrip_lengkap}
"""


def analyze_with_nvidia(transkrip_lengkap: str, cfg) -> list[dict]:
    """Legacy facade for NVIDIA NIM analysis."""
    from clipping.providers.nvidia import NvidiaNimProvider
    from clipping.providers.schema import build_clips_schema

    prompt = get_analysis_prompt(transkrip_lengkap, cfg.jumlah_clip, cfg.durasi_hook, cfg=cfg)
    schema = build_clips_schema(TARGET_ACCOUNTS)
    if getattr(cfg, "ai_settings", None) is not None:
        from clipping.providers.nvidia import NvidiaAdapter
        from clipping.providers.orchestrator import analyze_shared
        return analyze_shared(
            NvidiaAdapter(cfg), cfg, prompt, schema, transcript=transkrip_lengkap,
            requested_clips=cfg.jumlah_clip, min_duration=MIN_CLIP_DURATION,
            max_duration=MAX_CLIP_DURATION,
        )
    return NvidiaNimProvider.from_cfg(cfg).generate_clips(prompt, schema)


def analyze_with_vllm(transkrip_lengkap: str, cfg) -> list[dict]:
    """Analyze using the configured self-hosted server, with no cloud fallback."""
    from clipping.providers.schema import build_clips_schema
    from clipping.providers.vllm import VllmProvider

    prompt = get_analysis_prompt(transkrip_lengkap, cfg.jumlah_clip, cfg.durasi_hook, cfg=cfg)
    with VllmProvider.from_cfg(cfg) as provider:
        return provider.generate_clips(
            prompt,
            build_clips_schema(TARGET_ACCOUNTS),
            transcript=transkrip_lengkap,
            requested_clips=cfg.jumlah_clip,
            min_duration=MIN_CLIP_DURATION,
            max_duration=MAX_CLIP_DURATION,
        )


def analyze_with_litellm(transcript: str, cfg) -> list[dict]:
    """Analyze through the LiteLLM SDK (provider chosen by LITELLM_MODEL), with no cloud fallback."""
    from clipping.providers.litellm import LiteLLMProvider
    from clipping.providers.schema import build_clips_schema

    prompt = get_analysis_prompt(transcript, cfg.jumlah_clip, cfg.durasi_hook, cfg=cfg)
    return LiteLLMProvider.from_cfg(cfg).generate_clips(
        prompt,
        build_clips_schema(TARGET_ACCOUNTS),
        transcript=transcript,
        requested_clips=cfg.jumlah_clip,
        min_duration=MIN_CLIP_DURATION,
        max_duration=MAX_CLIP_DURATION,
    )


def analyze_with_ai(transkrip_lengkap: str, cfg) -> list[dict]:
    """Dispatch analysis; retain legacy NVIDIA-to-Gemini fallback only."""
    cfg.ai_run_meta = None
    provider = getattr(cfg, "ai_provider", "gemini")
    if provider == "vllm":
        return analyze_with_vllm(transkrip_lengkap, cfg)
    if provider == "litellm":
        return analyze_with_litellm(transkrip_lengkap, cfg)

    if provider == "nvidia":
        if getattr(cfg, "ai_settings", None) is not None:
            return analyze_with_nvidia(transkrip_lengkap, cfg)
        if not cfg.api_key_nvidia:
            print("⚠️ NVIDIA_API_KEY tidak ditemukan! Mencoba fallback ke Gemini...")
        else:
            try:
                return analyze_with_nvidia(transkrip_lengkap, cfg)
            except Exception as e:
                print(f"⚠️ NVIDIA API gagal: {e}. Fallback ke Gemini...")

    return analyze_with_gemini(transkrip_lengkap, cfg)


def analyze_with_gemini(transkrip_lengkap: str, cfg) -> list[dict]:
    """Legacy Gemini facade; live retry and prompt patch points remain here."""
    from clipping.providers.gemini import GeminiProvider
    from clipping.providers.schema import build_clips_schema, build_gemini_schema

    prompt = get_analysis_prompt(transkrip_lengkap, cfg.jumlah_clip, cfg.durasi_hook, cfg=cfg)
    provider = GeminiProvider(
        cfg,
        generate_json=_generate_json_with_retry,
        timeout_ms=REQUEST_TIMEOUT_MS,
    )
    if getattr(cfg, "ai_settings", None) is not None:
        return provider.generate_clips_shared(
            prompt, build_clips_schema(TARGET_ACCOUNTS), transcript=transkrip_lengkap,
            requested_clips=cfg.jumlah_clip,
            min_duration=MIN_CLIP_DURATION, max_duration=MAX_CLIP_DURATION,
        )
    return provider.generate_clips(prompt, build_gemini_schema(TARGET_ACCOUNTS))
