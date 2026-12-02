"""Run a single local CUDA llama.cpp server for all windows in one automatic job."""

from contextlib import contextmanager
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from clipping.providers.base import ContextOverflowError, InvalidOutputError
from clipping.providers.parsing import parse_clips
from highlight import CONTEXT_LIMIT, select_highlights


INSTALL = Path("/opt/osc-llama")


class Qwen:
    def __init__(self, socket_path):
        self.socket_path = socket_path

    def request(self, path, payload=None, *, timeout=180):
        conn = HTTPConnection("localhost", timeout=timeout)
        try:
            conn.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            conn.sock.settimeout(timeout)
            conn.sock.connect(str(self.socket_path))
            body = None if payload is None else json.dumps(payload).encode()
            conn.request("GET" if payload is None else "POST", path, body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"llama.cpp {path} returned HTTP {response.status}.")
            return json.load(response)
        finally:
            conn.close()

    def _tokens(self, messages):
        prompt = self.request("/apply-template", {"messages": messages})["prompt"]
        return self.request("/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"]

    def token_count(self, messages):
        return len(self._tokens(messages))

    def complete(self, messages, schema, budget):
        tokens = self._tokens(messages)
        if len(tokens) + budget > CONTEXT_LIMIT:
            raise ContextOverflowError("Highlight request exceeds the model context.")
        answer = self.request("/completion", {"prompt": tokens, "json_schema": schema, "temperature": 0,
                                              "n_predict": budget, "cache_prompt": True})
        if answer.get("stop_type") not in ("eos", "word") or answer.get("truncated"):
            raise InvalidOutputError("Qwen did not finish its structured highlight response.")
        item, = parse_clips(answer["content"], schema)
        return item


@contextmanager
def start_qwen():
    with tempfile.TemporaryDirectory(prefix="qwen-") as directory:
        sock = Path(directory) / "server.sock"
        model = Qwen(sock)
        cmd = [str(INSTALL / "llama-server"), "-m", str(INSTALL / "Qwen3-4B-Q4_K_M.gguf"),
               "--host", str(sock), "--device", "CUDA0", "--n-gpu-layers", "all",
               "--ctx-size", str(CONTEXT_LIMIT), "--parallel", "1", "--threads", "2", "--no-warmup",
               "--no-webui", "--chat-template-kwargs", '{"enable_thinking":false}']
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(INSTALL), env.get("LD_LIBRARY_PATH")]))
        proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 100
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"llama.cpp stopped during CUDA startup (exit {proc.returncode}).")
                try:
                    if model.request("/health", timeout=2).get("status") == "ok":
                        break
                except (OSError, RuntimeError):
                    pass
                time.sleep(0.4)
            else:
                raise RuntimeError("llama.cpp did not become ready within 100 seconds.")
            print("QWEN_GGUF_READY device=CUDA0 quantization=Q4_K_M", file=sys.stderr, flush=True)
            yield model
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    transcript = sys.stdin.read()
    with start_qwen() as model:
        selected = select_highlights(transcript, model, int(sys.argv[2]))
    Path(sys.argv[1]).write_text(json.dumps(selected, ensure_ascii=False), encoding="utf-8")
