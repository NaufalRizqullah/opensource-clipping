"""Share structured editing tasks across local llama.cpp and harness-backed models."""

from contextlib import contextmanager, nullcontext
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
    def __init__(self, socket_path, port=None):
        self.socket_path = socket_path
        self.port = port

    def request(self, path, payload=None, *, timeout=180):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            if self.port is None:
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
        install = Path(os.environ.get("OSC_LLAMA_DIR", INSTALL))
        cpu = os.environ.get("OSC_QWEN_DEVICE", "cpu" if os.name == "nt" else "cuda") == "cpu"
        host = ["--host", str(sock)]
        port = None
        if os.name == "nt":
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            host = ["--host", "127.0.0.1", "--port", str(port)]
        model = Qwen(sock, port)
        cmd = [str(install / ("llama-server.exe" if os.name == "nt" else "llama-server")),
               "-m", str(install / "Qwen3-4B-Q4_K_M.gguf"), *host,
               "--device", "none" if cpu else "CUDA0", "--n-gpu-layers", "0" if cpu else "all",
               "--ctx-size", str(CONTEXT_LIMIT), "--parallel", "1", "--threads", "2", "--no-warmup",
               "--no-webui", "--chat-template-kwargs", '{"enable_thinking":false}']
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(install), env.get("LD_LIBRARY_PATH")]))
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
            print(f"QWEN_GGUF_READY device={'CPU' if cpu else 'CUDA0'} quantization=Q4_K_M", file=sys.stderr, flush=True)
            yield model
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def main():
    transcript = sys.stdin.read()
    if directory := os.environ.get("OSC_AI_RELAY"):
        from ai_relay import RemoteModel
        session = nullcontext(RemoteModel(directory))
    else:
        session = start_qwen()
    with session as model:
        if sys.argv[2] == "voiceover":
            from voiceover import write_script
            selected = write_script(json.loads(transcript), model)
        elif sys.argv[2] == "bgm_mood":
            from bgm import choose_mood
            selected = [choose_mood(excerpt, model) for excerpt in json.loads(transcript)]
        elif sys.argv[2] == "typography":
            from kinetic import choose_plan
            selected = choose_plan(json.loads(transcript), model)
        elif sys.argv[2] == "social_metadata":
            from social_metadata import generate_social
            request = json.loads(transcript)
            selected = [generate_social(text, model, request["video_id"]) for text in request["excerpts"]]
        elif sys.argv[2] == "hook_v2":
            from hook_v2 import DEFAULT_HOOK_V2_ITEMS, select_items
            count = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_HOOK_V2_ITEMS
            selected = select_items(json.loads(transcript), model, count)
        elif sys.argv[2] == "broll":
            from broll_placement import choose_placement
            selected = choose_placement(json.loads(transcript), model)
        elif sys.argv[2] == "silence_trim":
            from silence_trim import choose_cuts
            request = json.loads(transcript)
            selected = choose_cuts(request["candidates"], request["frames"], model)
        else:
            limits = {}
            if "OSC_SELECTION_DEADLINE" in os.environ:
                limits = {"selection_deadline": float(os.environ["OSC_SELECTION_DEADLINE"]),
                          "calls_per_clip": int(os.environ["OSC_CALLS_PER_CLIP"])}
            # Only the YouTube tool can populate this file in the fresh selection directory.
            replay = Path(sys.argv[1]).with_name("replay.json")
            try:
                limits["replay_peaks"] = json.loads(replay.read_text(encoding="utf-8"))
            except (OSError, ValueError, RecursionError):
                pass
            selected = select_highlights(transcript, model, int(sys.argv[2]),
                                         social_metadata=sys.argv[3:4] == ["--social"],
                                         video_id=sys.argv[4] if len(sys.argv) == 5 else None, **limits)
    Path(sys.argv[1]).write_text(json.dumps(selected, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
