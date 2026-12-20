"""Workspace side of remote inference. One renderer and one outstanding text request per job."""

import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time


def write_packet(path, packet):
    pending = path.with_suffix(".new")
    pending.write_text(json.dumps(packet, ensure_ascii=False), encoding="utf-8")
    pending.replace(path)


class RemoteModel:
    def __init__(self, directory):
        self.directory = Path(directory)

    @staticmethod
    def token_count(messages):
        # No local tokenizer matches every remote model. Plan conservatively by
        # UTF-8 bytes with headroom for chat framing, the schema and generation.
        return 3072 + sum(len(m["content"].encode()) for m in messages)

    def complete(self, messages, schema, budget):
        from clipping.providers.base import ContextOverflowError, InvalidOutputError
        from clipping.providers.parsing import parse_clips
        from highlight import CONTEXT_LIMIT

        if self.token_count(messages) + budget > CONTEXT_LIMIT:
            raise ContextOverflowError("Remote inference request exceeds the text budget.")
        request_id = secrets.token_hex(12)
        request, response = self.directory / "request", self.directory / "response"
        write_packet(request, {"kind": "infer", "id": request_id, "messages": messages,
                               "schema": schema, "budget": budget})
        deadline = time.monotonic() + 180
        while not response.exists():
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out waiting for harness inference.")
            time.sleep(0.1)
        answer = json.loads(response.read_text(encoding="utf-8"))
        response.unlink()
        if answer.get("id") == request_id and answer.get("limit") == "calls":
            from clip_batch import CALL_LIMIT_EXIT
            raise SystemExit(CALL_LIMIT_EXIT)
        if answer.get("id") != request_id or "content" not in answer:
            raise RuntimeError("Remote inference failed.")
        try:
            item, = parse_clips(answer["content"], schema)
        except InvalidOutputError:
            raise InvalidOutputError("Remote model did not return the requested JSON schema.") from None
        return item


def run_renderer(directory):
    # Keep the same process and intermediate media alive across model calls.
    # Never execute content received from the model.
    status = "failed"
    os.environ["OSC_RENDER_RECEIPT"] = str(directory / "stage")
    try:
        from workspace_job import run

        packet = json.loads((directory / "job").read_text(encoding="utf-8"))
        (directory / "job").unlink()
        os.environ.update(OSC_AI_PROVIDER=packet["provider"], OSC_AI_MODEL=packet["model"],
                          OSC_AI_RELAY=str(directory))
        run(Path("/job/input"), Path("/job/output"), packet["job"], job_id=directory.name)
        status = "done"
    finally:
        stage = directory / "stage"
        write_packet(directory / "result", {"kind": status,
                                            "stage": stage.read_text(encoding="ascii") if stage.exists() else ""})


def exchange(directory, packet):
    if "job" in packet:
        directory.mkdir(mode=0o700)
        write_packet(directory / "job", packet)
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(directory), "--run"],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   start_new_session=True)
        (directory / "pid").write_text(str(process.pid), encoding="ascii")
    elif "id" in packet:
        request = directory / "request"
        if packet["id"] != json.loads(request.read_text(encoding="utf-8"))["id"]:
            raise ValueError("Inference response is out of sequence.")
        request.unlink()
        write_packet(directory / "response", packet)
    deadline = time.monotonic() + 15
    pid = int((directory / "pid").read_text(encoding="ascii"))
    while time.monotonic() < deadline:
        for name in ("result", "request"):
            path = directory / name
            if path.is_file():
                return json.loads(path.read_text(encoding="utf-8"))
        if sys.platform == "linux":
            try:
                os.kill(pid, 0)  # Existence check only. A terminated renderer cannot answer another poll.
            except ProcessLookupError:
                if not (directory / "result").exists():
                    return {"kind": "failed"}
        time.sleep(0.15)
    return {"kind": "waiting"}


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if sys.argv[2:] == ["--run"]:
        run_renderer(folder)
    else:
        print(json.dumps(exchange(folder, json.load(sys.stdin)), ensure_ascii=False))
