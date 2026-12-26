"""Offline checks for the authenticated Starwish tool and its media-only handoff."""

import importlib
import io
import json
from pathlib import Path
import sys

import pytest


@pytest.fixture
def downloader(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "extension/agent/starwish/opensource-clipping"))
    monkeypatch.syspath_prepend(str(root / "web" / "api"))
    return importlib.import_module("youtube_download")


def test_only_public_media_and_cues_leave_the_tool(downloader, monkeypatch, tmp_path):
    yt_dlp = pytest.importorskip("yt_dlp")
    from yt_dlp.cookies import YoutubeDLCookieJar
    from types import SimpleNamespace
    jar = tmp_path / "test-jar"
    jar.write_bytes(b"# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tsynthetic\n"
                    b".example.org\tTRUE\t/\tTRUE\t0\tOTHER\tunrelated\n")
    monkeypatch.setenv("OSC_YOUTUBE_COOKIES", str(jar))
    target = tmp_path / "out"
    target.mkdir()
    video_id = "kR8bhkVAgBY"

    class YDL:
        _js_runtimes = {"deno": SimpleNamespace(info=SimpleNamespace(version="2.9.8", supported=True))}
        def __init__(self, opts):
            self.opts = opts
            assert "no-certifi" in opts["compat_opts"] and opts["nocheckcertificate"] is False
            assert "synthetic" in opts["cookiefile"].getvalue() and "unrelated" not in opts["cookiefile"].getvalue()
            deno = Path(downloader.__file__).resolve().parent / ".ytdeps/bin/deno"
            assert opts["js_runtimes"] == {"deno": {"path": str(deno)}}
            self.cookiejar = YoutubeDLCookieJar(opts["cookiefile"])
            self.cookiejar.load()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def extract_info(self, url, *, download):
            assert download and url == "https://www.youtube.com/watch?v=" + video_id
            info = {"id": video_id, "availability": "public", "language": "en",
                    "subtitles": {"en": [{"ext": "json3", "url": "https://www.youtube.com/private-link"}]}}
            check = self.opts["match_filter"]
            assert check(info) is None and check(info | {"is_live": True})
            for availability in ("private", "unlisted", "subscriber_only", None):
                assert check(info | {"availability": availability})
            Path(self.opts["outtmpl"].replace("%(ext)s", "mp4")).write_bytes(b"mp4")
            return info

        def urlopen(self, url):
            assert url.endswith("/private-link")
            return io.StringIO(json.dumps({"events": [
                {"tStartMs": 50, "dDurationMs": 1500, "segs": [{"utf8": ">> Hello"}]}]}))

    monkeypatch.setattr(yt_dlp, "YoutubeDL", YDL)
    log = io.StringIO()
    monkeypatch.setattr(sys, "__stderr__", log)
    downloader.fetch(video_id, "en", target)
    assert "JS runtime: deno 2.9.8 (supported)" in log.getvalue()
    assert "YouTube watch URL cookie header: present" in log.getvalue()
    assert all(s not in log.getvalue() for s in ("SID=", "synthetic", "unrelated"))
    assert {p.name for p in target.iterdir()} == {video_id + ".parts.json", video_id + ".0000.part", "captions.json"}
    track = json.loads((target / "captions.json").read_text())
    assert track == {"source": "youtube_manual", "language": "en",
                     "cues": [{"start": 0.05, "end": 1.55, "text": "Hello", "words": []}]}
    verification = tmp_path / "verification"
    verification.mkdir()
    downloader.fetch(video_id, "en", verification, verify_fit=True)
    assert "VERIFIED_MP4_BYTES 3" in log.getvalue()
    assert not list(verification.iterdir())
    monkeypatch.setattr(YDL, "urlopen", lambda *args: pytest.fail("Forced Whisper fetched a caption track"))
    downloader.fetch(video_id, "skip", verification)
    assert {p.name for p in verification.iterdir()} == {video_id + ".parts.json", video_id + ".0000.part"}

    # Replay hints are independent of the subtitle source. Never pass through arbitrary fields.
    original = YDL.extract_info
    def with_replay(self, *args, **kwargs):
        return dict(original(self, *args, **kwargs), heatmap=[
            dict(start_time=10, end_time=30, value=.95, url="private", note="not for the model"),
        ])
    monkeypatch.setattr(YDL, "extract_info", with_replay)
    for enabled in (True, False):
        out = tmp_path / f"replay-{enabled}"
        out.mkdir()
        downloader.fetch(video_id, "skip", out, use_replay_heatmap=enabled)
        path = out / "replay.json"
        assert path.exists() == enabled
        if enabled:
            assert json.loads(path.read_text()) == [dict(start=10, end=30, score=.95, marked=False)]


@pytest.mark.parametrize(("tracks", "ready"), [
    ([{"vcodec": "avc1", "acodec": "mp4a", "height": 720, "ext": "mp4"}], True),
    ([{"vcodec": "vp9", "acodec": "none"}, {"vcodec": "none", "acodec": "opus"}], True),
    ([{"vcodec": "none", "acodec": "none", "ext": "mhtml"}], False),
    ([{"vcodec": "avc1", "acodec": "none"}], False),
])
def test_cpu_format_check_skips_download_and_requires_audio_and_video(downloader, monkeypatch, tmp_path, capsys, tracks, ready):
    yt_dlp = pytest.importorskip("yt_dlp")
    jar = tmp_path / "session"
    jar.write_bytes(b"# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tsynthetic\n")
    output = tmp_path / "output"
    output.mkdir()
    monkeypatch.setenv("OSC_YOUTUBE_COOKIES", str(jar))
    monkeypatch.setenv("STARWISH_OUTPUT_DIR", str(output))
    def extract(ydl, url, *, download):
        assert download is False and url.endswith("mewsIHj4xmw")
        return {"id": "mewsIHj4xmw", "availability": "public", "requested_formats": tracks,
                "url": "https://private.invalid/signed?token=secret"}
    monkeypatch.setattr(yt_dlp.YoutubeDL, "extract_info", extract)
    assert downloader.main(["--formats-only", "mewsIHj4xmw", "auto"]) == (0 if ready else 1)
    captured = capsys.readouterr()
    assert ("YOUTUBE_FORMATS_READY " in captured.out) == ready
    assert "secret" not in captured.out + captured.err and not list(output.iterdir())


@pytest.mark.parametrize(("failure", "diagnostic"), [
    ("Sign in - synthetic-cookie", "YouTube declined this authenticated session."),
    ("synthetic-cookie Requested format is not available", "YouTube did not offer a playable video and audio combination."),
    ("HTTP Error 429: synthetic-cookie", "The source server denied or rate-limited the media request."),
    ("synthetic-cookie", "Private YouTube downloader failed (ValueError)."),
])
def test_downloader_errors_do_not_print_session_details(downloader, monkeypatch, tmp_path, capsys, failure, diagnostic):
    monkeypatch.setenv("STARWISH_OUTPUT_DIR", str(tmp_path))
    def denied(*args):
        print("synthetic-cookie", file=sys.stderr)
        raise ValueError(failure)
    monkeypatch.setattr(downloader, "fetch", denied)
    assert downloader.main(["kR8bhkVAgBY", "auto"]) == 1
    out, err = capsys.readouterr()
    assert not out and err.splitlines()[0] == diagnostic
    assert "youtube_download.py:" in err and "synthetic-cookie" not in err


def test_wrapped_transport_status_is_reported_without_session_data(downloader, capsys):
    from types import SimpleNamespace
    utils = pytest.importorskip("yt_dlp.utils")
    errors = pytest.importorskip("yt_dlp.networking.exceptions")
    http = errors.HTTPError(SimpleNamespace(status=502, reason="synthetic-cookie"))
    extractor = utils.ExtractorError("synthetic-cookie", cause=http)
    wrapper = utils.DownloadError("synthetic-cookie", exc_info=(type(extractor), extractor, None))
    downloader.report_source_cause(wrapper)
    err = capsys.readouterr().err
    assert "HTTP 502" in err and "ExtractorError" in err and "synthetic-cookie" not in err


def test_wrapped_text_only_http_code_omits_the_rest_of_the_message(downloader, capsys):
    try:
        raise Exception("HTTP Error 503: synthetic-cookie")
    except Exception as inner:
        outer = RuntimeError("download failed")
        outer.__cause__ = inner
    downloader.report_source_cause(outer)
    err = capsys.readouterr().err
    assert "HTTP 503" in err and "test_starwish_youtube_download.py:" in err and "synthetic-cookie" not in err


@pytest.mark.parametrize(("offers", "cap", "expected"), [
    (["mp4-360", "webm-720", "audio"], None, ["webm-720", "audio"]),
    (["mp4-360", "mp4-480"], None, ["mp4-480"]),
    (["webm-480"], None, ["webm-480"]),
    (["mp4-360", "mp4-1080", "mp4-2160"], None, ["mp4-1080"]),
    (["mp4-1440", "mp4-2160"], 1440, ["mp4-1440"]),
    (["mp4-1440", "mp4-2160"], 2160, ["mp4-2160"]),
    (["mp4-1440", "mp4-2160"], None, []),
    (["portrait-1080", "mp4-2160"], None, ["portrait-1080"]),
    (["video-only", "mp4-480"], None, ["mp4-480"]),
    (["video-only"], None, []), (["audio"], None, []), (["storyboard"], None, []),
])
def test_source_picks_highest_playable_resolution(downloader, tmp_path, monkeypatch, offers, cap, expected):
    yt_dlp = pytest.importorskip("yt_dlp")
    jar = tmp_path / "cookies"
    jar.write_bytes(b"# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tsynthetic\n")
    monkeypatch.setenv("OSC_YOUTUBE_COOKIES", str(jar))
    log = io.StringIO()
    monkeypatch.setattr(sys, "__stderr__", log)
    choices = {
        "video-only": (1080, "mp4", "avc1", "none"),
        "audio": (None, "webm", "none", "opus"),
        "storyboard": (90, "mhtml", "none", "none"),
        "portrait-1080": (1920, "mp4", "avc1", "mp4a"),
        "webm-480": (480, "webm", "vp9", "opus"),
        "webm-720": (720, "webm", "vp9", "none"),
    }
    choices.update({f"mp4-{h}": (h, "mp4", "avc1", "mp4a") for h in (360, 480, 1080, 1440, 2160)})
    def inspect_selection(ydl, url, *, download):
        formats = []
        for name in offers:
            height, ext, vc, ac = choices[name]
            width = 1080 if name == "portrait-1080" else height and height * 2
            formats.append(dict(format_id=name, url="https://private.invalid/media?sig=secret",
                                ext=ext, height=height, width=width, vcodec=vc, acodec=ac,
                                protocol="https", filesize=1200, http_headers={"Cookie": "SID=secret"}))
        ydl.sort_formats({"formats": formats})
        result = ydl._select_formats(formats, ydl.format_selector)
        tracks = (result[0].get("requested_formats") or result) if result else []
        assert [t["format_id"] for t in tracks] == expected
        assert ydl.params["postprocessors"] == [{"key": "FFmpegVideoConvertor", "preferedformat": "mp4"}]
        raise downloader.DownloadFailure("End of offline format check.")
    monkeypatch.setattr(yt_dlp.YoutubeDL, "extract_info", inspect_selection)
    with pytest.raises(downloader.DownloadFailure, match="End of offline"):
        downloader.fetch("mewsIHj4xmw", "auto", tmp_path, **({"source_height": cap} if cap else {}))
    assert "Offered formats" in log.getvalue() and ("Selected source" in log.getvalue()) == bool(expected)
    assert all(s not in log.getvalue() for s in ("private.invalid", "SID=", "secret", "?sig="))


def test_disk_budget_checks_mux_peak_audio_alternatives_and_unknown_sizes(downloader, monkeypatch, tmp_path):
    from types import SimpleNamespace
    yt_dlp = pytest.importorskip("yt_dlp")
    mib = 1024 ** 2
    monkeypatch.setattr(downloader.shutil, "disk_usage", lambda p: SimpleNamespace(free=100*mib))
    def track(name, h, size, vc, ac, ext):
        return dict(format_id=name, height=h, width=h and h*2, filesize=size and size*mib,
                    vcodec=vc, acodec=ac, ext=ext, protocol="https", url="https://example.invalid/media")
    audios = [track("small", None, 2, "none", "mp4a", "m4a"), track("large", None, 15, "none", "mp4a", "m4a")]
    videos = [track("480", 480, 20, "avc1", "mp4a", "mp4"), track("720", 720, 36, "avc1", "none", "mp4"),
              track("1080-too-big", 1080, 95, "avc1", "mp4a", "mp4"),
              track("1080-no-size", 1080, None, "avc1", "mp4a", "mp4")]
    with yt_dlp.YoutubeDL({"quiet":True}) as ydl:
        result = list(downloader.select_source_formats(ydl, {"formats":audios+videos,
                      "incomplete_formats":False, "has_merged_format":True}, 1080, tmp_path, tmp_path, None))
    assert [t["format_id"] for t in result[0]["requested_formats"]] == ["720", "small"]
    assert downloader.track_size(None, {"filesize_approx":100}, 10) == (100, "estimate")
    assert downloader.track_size(None, {"tbr":800}, 10) == (1000000, "bitrate")


def test_yt_dlp_warning_log_hides_credentials_and_deduplicates(downloader, monkeypatch):
    stream = io.StringIO()
    monkeypatch.setattr(sys, "__stderr__", stream)
    logger = downloader.DownloadLogger()
    for _ in range(2):
        logger.warning("Formats missing a URL, SABR streaming. https://private.invalid/?token=secret")
    logger.warning("Cookie: SID=secret")
    logger.debug("SID=secret")
    logger.error("https://private.invalid/?token=secret")
    text = stream.getvalue()
    assert text.count("SABR") == 1 and "URL is missing" in text and "text withheld" in text
    assert all(s not in text for s in ("private.invalid", "secret", "SID="))


def test_real_yt_dlp_ffmpeg_failure_keeps_status_and_drops_session_data(downloader, tmp_path, monkeypatch, capsys):
    ffmpeg = pytest.importorskip("yt_dlp.postprocessor.ffmpeg")
    stderr = ("Cookie: SID=synthetic-secret\nSet-Cookie: KEY=other-secret\n"
              "[mp4] moov atom not found\n"
              "https://cdn.invalid/private?sig=secret-signature: Invalid data found when processing input\n"
              "Conversion failed!\n")
    monkeypatch.setattr(ffmpeg.Popen, "run", lambda *a, **kw: ("", stderr, 13))
    pp = ffmpeg.FFmpegPostProcessor()
    pp.basename = "ffmpeg"
    pp._paths = {"ffmpeg": "ffmpeg"}
    monkeypatch.setattr(pp, "check_version", lambda: None)
    monkeypatch.setattr(pp, "write_debug", lambda *args: None)
    media = tmp_path / "source.mp4"
    media.write_bytes(b"test")
    with pytest.raises(ffmpeg.FFmpegPostProcessorError) as err:
        pp.real_run_ffmpeg([(str(media), [])], [(str(tmp_path / "out.mp4"), [])])
    outer = RuntimeError("download failed")
    outer.__cause__ = err.value
    downloader.report_source_cause(outer)
    output = capsys.readouterr().err
    assert "FFmpeg exit code 13" in output
    assert "moov atom not found" in output and "Invalid data found when processing input" in output
    assert all(s not in output for s in ("secret", "cdn.invalid", "Cookie", "SID=", "?sig="))
    downloader.report_ffmpeg_failure(ffmpeg.FFmpegPostProcessorError("unknown message with synthetic-secret"))
    assert capsys.readouterr().err.strip() == "FFmpeg: no recognized diagnostic in stderr"


def test_disk_measurements_only_show_generated_media_names(downloader, tmp_path, monkeypatch):
    (tmp_path / "source.f123.mp4").write_bytes(b"\x00\x00\x00\x10ftyp")
    (tmp_path / "source.f456.m4a").write_bytes(b"<html>synthetic-secret</html>")
    (tmp_path / "source.private-token.mp4").write_bytes(b"private-token")
    output = io.StringIO()
    monkeypatch.setattr(sys, "__stderr__", output)
    downloader.report_scratch_media(tmp_path)
    measurement = output.getvalue()
    assert "Temporary disk free:" in measurement and "source.f123.mp4: 8 bytes, signature=ISO base media" in measurement
    assert "source.f456.m4a:" in measurement and "signature=HTML" in measurement
    assert "synthetic-secret" not in measurement and "private-token" not in measurement


def test_real_https_trusts_runtime_ca_and_checks_hostname_and_issuer(downloader, tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import os
    import ssl
    from threading import Thread

    x509 = pytest.importorskip("cryptography.x509")
    pytest.importorskip("yt_dlp")
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID
    from yt_dlp import YoutubeDL
    from yt_dlp.networking.exceptions import CertificateVerifyError

    now = datetime.now(timezone.utc)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Disposable test CA")])
    leaf_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    template = (x509.CertificateBuilder().issuer_name(ca_name).not_valid_before(now - timedelta(days=1))
                .not_valid_after(now + timedelta(days=1)))
    ca = (template.serial_number(1).subject_name(ca_name).public_key(ca_key.public_key())
          .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
          .add_extension(x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True)
          .sign(ca_key, hashes.SHA256()))
    leaf = (template.serial_number(2).subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")]))
            .public_key(leaf_key.public_key()).add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]),
                                                          critical=False).sign(ca_key, hashes.SHA256()))
    pem = serialization.Encoding.PEM
    bundle, cert, key = (tmp_path / name for name in ("ca.pem", "leaf.pem", "key.pem"))
    bundle.write_bytes(ca.public_bytes(pem))
    cert.write_bytes(leaf.public_bytes(pem))
    key.write_bytes(leaf_key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    options = {"compat_opts": {"no-certifi"}, "nocheckcertificate": False, "proxy": "", "socket_timeout": 5}
    try:
        for name in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS"):
            monkeypatch.delenv(name, raising=False)
        url = f"https://localhost:{server.server_port}/"
        with downloader.runtime_ca(tmp_path), YoutubeDL(options) as ydl, pytest.raises(CertificateVerifyError):
            ydl.urlopen(url)
        monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(bundle))
        with downloader.runtime_ca(tmp_path), YoutubeDL(options) as ydl:
            with ydl.urlopen(url) as response:
                assert response.status == 204
            with pytest.raises(CertificateVerifyError):
                ydl.urlopen(f"https://127.0.0.1:{server.server_port}/")
        assert "SSL_CERT_FILE" not in os.environ
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_runtime_ca_preserves_explicit_trust_file_and_rejects_missing_extra(downloader, tmp_path, monkeypatch):
    import os
    import ssl

    key = ssl.get_default_verify_paths().openssl_cafile_env
    primary, extra = tmp_path / "primary.pem", tmp_path / "extra.pem"
    primary.write_bytes(b"primary")
    extra.write_bytes(b"extra")
    monkeypatch.setenv(key, str(primary))
    monkeypatch.setenv("NODE_EXTRA_CA_CERTS", str(extra))
    for other in ("CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE"):
        monkeypatch.delenv(other, raising=False)
    with downloader.runtime_ca(tmp_path):
        assert Path(os.environ[key]).read_bytes() == b"primary\nextra"
    assert os.environ[key] == str(primary)
    extra.unlink()
    with pytest.raises(downloader.DownloadFailure, match="NODE_EXTRA_CA_CERTS"):
        with downloader.runtime_ca(tmp_path):
            pytest.fail("A missing configured CA must stop the download")


@pytest.mark.parametrize("writer", ["stream", "file"])
@pytest.mark.parametrize("length", [8, 16, 23])
def test_parts_roundtrip_and_corruption(downloader, tmp_path, monkeypatch, writer, length):
    import hashlib
    import media_parts as parts

    monkeypatch.setattr(parts, "BLOCK", 3)
    monkeypatch.setattr(parts, "PART_BYTES", 8)
    data = bytes(range(length))
    if writer == "stream":
        result = parts.split_stream(io.BytesIO(data), tmp_path, "source")
    else:
        original = tmp_path / "original.mp4"
        original.write_bytes(data)
        result = parts.split_file(original, tmp_path, "source")
        assert original.stat().st_size == 0
    assert result["sha256"] == hashlib.sha256(data).hexdigest() and result["bytes"] == length
    assert result["parts"] == (length + 7) // 8
    manifest = tmp_path / "source.parts.json"
    target = tmp_path / "assembled.mp4"
    parts.join_parts(manifest, "source", target)
    assert target.read_bytes() == data
    target.unlink()
    first = tmp_path / "source.0000.part"
    first.write_bytes(b"x" * 8)
    with pytest.raises(ValueError, match="SHA-256"):
        parts.join_parts(manifest, "source", target)
    first.unlink()
    with pytest.raises(ValueError, match="Missing"):
        parts.join_parts(manifest, "source", target)
    assert not target.exists()


def test_exact_1080_selects_streaming_pair_that_fits_once(downloader, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from yt_dlp import YoutubeDL

    monkeypatch.setattr(downloader.shutil, "disk_usage", lambda p: SimpleNamespace(free=499_732_480))
    def track(name, height, size, vc, ac):
        return dict(format_id=name, height=height, width=height and 1920, filesize=size,
                    vcodec=vc, acodec=ac, ext="mp4" if height else "m4a", protocol="https",
                    url="https://test.googlevideo.com/test")
    audio = track("a", None, 20_000_000, "none", "mp4a")
    low = track("low", 720, 60_000_000, "avc1", "none")
    high = track("high", 1080, 428_367_606, "av01", "none")
    with YoutubeDL({"quiet":True}) as ydl:
        def select(formats):
            return list(downloader.select_source_formats(ydl, {"formats":formats, "incomplete_formats":False,
                        "has_merged_format":True}, 1080, tmp_path, tmp_path, None, exact=True))
        result, = select([audio, low, high])
        assert result["_osc_stream_mux"] and [t["format_id"] for t in result["requested_formats"]] == ["high", "a"]
        assert select([audio, low]) == []


@pytest.mark.parametrize("status,content_range,payload,good", [
    (206, "bytes 0-2/3", b"abc", True), (200, None, b"abc", True),
    (206, "bytes 1-3/4", b"abc", False), (200, None, b"ab", False), (200, None, b"abcd", False),
])
def test_verified_media_range(downloader, status, content_range, payload, good):
    from types import SimpleNamespace
    response = io.BytesIO(payload)
    response.status = status
    response.headers = {"Content-Range":content_range}
    def fetch(request):
        assert request.headers["Range"] == "bytes=0-2"
        return response
    dest = io.BytesIO()
    track = {"filesize":3, "url":"https://test.googlevideo.com/media"}
    if good:
        downloader.copy_remote_track(SimpleNamespace(urlopen=fetch), track, dest)
        assert dest.getvalue() == b"abc"
    else:
        with pytest.raises(downloader.DownloadFailure):
            downloader.copy_remote_track(SimpleNamespace(urlopen=fetch), track, dest)


def test_mux_uses_ordinary_pipes_and_releases_audio_before_deferred_parts(downloader, monkeypatch, tmp_path):
    import media_parts
    import subprocess

    video = b"0123456789abcdefgh"
    audio = b"sound"
    monkeypatch.setattr(media_parts, "PART_BYTES", 8)
    monkeypatch.setattr(media_parts, "BLOCK", 4)
    real_popen = subprocess.Popen

    def fake_ffmpeg(args, **kwargs):
        # A real child reads stdin and seeks the audio input, then writes stdout.
        path = args[args.index("-map") - 1]
        code = ("import sys; from pathlib import Path; "
                "audio=Path(sys.argv[1]).read_bytes(); "
                "sys.stdout.buffer.write(sys.stdin.buffer.read()+audio)")
        return real_popen([sys.executable, "-c", code, path], **kwargs)

    monkeypatch.setattr(downloader.subprocess, "Popen", fake_ffmpeg)
    monkeypatch.setattr(downloader, "copy_remote_track", lambda ydl, track, out: out.write(track))
    original_open = Path.open
    def check_open(path, *args, **kwargs):
        if path.name == "src.0000.part" and args and args[0] == "xb":
            assert not (tmp_path / "mux-audio.m4a").exists()
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", check_open)
    receipt = downloader.stream_mux_parts(None, [video, audio], tmp_path, "src")
    assert receipt["parts"] == 3
    media_parts.join_parts(tmp_path / "src.parts.json", "src", tmp_path / "output.mp4")
    assert (tmp_path / "output.mp4").read_bytes() == video + audio
