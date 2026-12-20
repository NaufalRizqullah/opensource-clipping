"""Keep API regression tests away from user credentials and persisted jobs."""

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import pytest

_test_state = tempfile.TemporaryDirectory(prefix="osc-tests-")
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["OSC_JOB_STORE_PATH"] = str(Path(_test_state.name) / "jobs.json")
os.environ["OSC_LOG_DIR"] = str(Path(_test_state.name) / "logs")


@pytest.fixture(scope="session", autouse=True)
def cleanup_test_state():
    yield
    from scripts.studio_logging import close_logging
    close_logging()
    _test_state.cleanup()


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    """Run the real orchestrators against the same offline media and AI adapters."""
    import clipping
    from web.api import config_adapter, store, worker

    monkeypatch.setattr(store, "PERSIST_PATH", str(tmp_path / "jobs.json"))
    monkeypatch.setattr(store, "_jobs", {})
    monkeypatch.setattr(config_adapter, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(worker, "_settings_env", {"GOOGLE_API_KEY": "test-key", "NVIDIA_API_KEY": ""})
    calls = SimpleNamespace(download=[], transcribe=[], analyze=[], render=[], extract=[])
    state = SimpleNamespace(clips=[{"rank": 1}], results=None, on_download=None, on_render=None)

    def download(url, destination, *args, **kwargs):
        calls.download.append(kwargs)
        Path(destination).write_bytes(b"video")
        if state.on_download:
            state.on_download()

    def transcribe(*args, **kwargs):
        calls.transcribe.append(kwargs)
        return "transcript", [{"text": "hello"}]

    def analyze(*args):
        calls.analyze.append(args)
        return state.clips

    def render(rank, clip, ratio, glitch, segments, cfg, encoder, **kwargs):
        calls.render.append(rank)
        path = Path(cfg.outputs_dir) / f"clip #{rank}.mp4"
        path.write_bytes(b"clip")
        result = {"rank": rank, "status": "success", "video_exists": True, "video_path": str(path)}
        if state.results is not None:
            result = state.results[len(calls.render) - 1]
        if state.on_render:
            state.on_render()
        return result

    def extract(video, audio):
        calls.extract.append((video, audio))
        Path(audio).write_bytes(b"audio")

    substitutes = {
        "engine": SimpleNamespace(download_video=download, transcribe_video=transcribe, analyze_with_ai=analyze),
        "metadata": SimpleNamespace(
            normalize_and_validate=lambda data: data, print_preview=lambda data: None,
            save_metadata_preview=lambda *a, **k: None,
        ),
        "studio": SimpleNamespace(
            _is_vertical_ratio=lambda ratio: ratio == "9:16", _get_render_dims=lambda *a, **k: (1080, 1920),
            detect_video_encoder=lambda *a, **k: "libx264", proses_klip=render,
            siapkan_glitch_video=lambda *a, **k: None,
        ),
        "diarization": SimpleNamespace(extract_audio=extract, run_diarization=lambda *a, **k: []),
        "hook_manager": SimpleNamespace(),
        "voiceover": SimpleNamespace(),
    }
    for name, module in substitutes.items():
        monkeypatch.setattr(clipping, name, module, raising=False)
        monkeypatch.setitem(sys.modules, f"clipping.{name}", module)
    cap = SimpleNamespace(get=lambda *a: 1080, release=lambda: None)
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(VideoCapture=lambda *a: cap, CAP_PROP_FRAME_HEIGHT=4))
    payload = {"url": "https://example.test/video", "use_hook_glitch": False}

    def run(**overrides):
        data = dict(payload, **overrides)
        job_id = store.create_job(config=data)
        worker._run_pipeline_sync(job_id, data)
        return store.get_job(job_id)

    return SimpleNamespace(root=tmp_path, calls=calls, state=state, run=run, payload=payload)
