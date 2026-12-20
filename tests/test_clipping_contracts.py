"""Public schema checks with no optional dependencies or network."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from clipping import ClipError, ClipProgress, ClipRequest, ExecutionContext


URL = "https://example.test/video"


def test_public_import_works_without_site_packages():
    subprocess.run([sys.executable, "-B", "-S", "-c", """
import sys
from clipping import ClipError, ClipProgress, ClipRequest, ClipResult, ClippingEngine, ExecutionContext
assert not set(sys.modules).intersection({
    'clipping.config', 'clipping.engine', 'clipping.runner', 'clipping.studio',
    'torch', 'cv2', 'faster_whisper', 'fastapi', 'web', 'google', 'litellm',
    'facebook_uploader', 'youtube_uploader',
})
"""], check=True, cwd=Path(__file__).resolve().parents[1])


def test_schema_round_trip_keeps_provider_access_out_of_public_request(tmp_path):
    request = ClipRequest(source=URL, max_clips=3, aspect_ratio="4:5", subtitles=False)
    payload = json.loads(json.dumps(request.to_dict()))
    assert payload["schema_version"] == 1
    assert request == ClipRequest.from_dict(payload)
    event = ClipProgress("render", "Render selesai", 75, 1)
    assert ClipProgress(**json.loads(json.dumps(event.to_dict()))) == event
    ctx = ExecutionContext(job_id="example", work_dir=tmp_path, environ={"GOOGLE_API_KEY": "private"})
    assert not hasattr(ctx, "to_dict") and "private" not in repr(ctx)
    assert "environ" not in payload and "job_id" not in payload


@pytest.mark.parametrize("options", [
    {"max_clips": 0}, {"max_clips": True}, {"max_clips": 2.1}, {"schema_version": True},
    {"source_platform": "unsupported"}, {"schema_version": 2}, {"aspect_ratio": "2:3"},
    {"video_scale_algo": "fake"}, {"subtitles": "false"}, {"source": " "},
    {"source": "file:///video.mp4"}, {"source": "https://user:private@example.test"},
    {"source": "example.webm", "source_platform": "local"},
    {"source_platform": "tiktok", "use_dlp_subs": True},
    {"litellm_api_key": "private"}, {"work_dir": "arbitrary"},
])
def test_invalid_payload_rejected_before_execution(options):
    with pytest.raises(ClipError) as error:
        ClipRequest.from_dict({"source": URL, **options})
    assert error.value.code in {"INVALID_REQUEST", "INVALID_SOURCE"}
    assert "private" not in json.dumps(error.value.to_dict())


@pytest.mark.parametrize("job_id", ["", "..", "../other", "folder/job", "x\\y", "C:foo", "NUL"])
def test_job_id_is_one_path_component(job_id, tmp_path):
    with pytest.raises(ClipError) as error:
        ExecutionContext(job_id=job_id, work_dir=tmp_path)
    assert error.value.code == "INVALID_CONTEXT"
