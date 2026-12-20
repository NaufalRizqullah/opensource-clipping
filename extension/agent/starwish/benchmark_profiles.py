"""Measure local packaging, never run an installer, provider, model or media job."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


def peak_rss_bytes():
    """Peak resident memory of this builder process, excluding child processes."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                        ("peak", ctypes.c_size_t), ("rest", ctypes.c_size_t * 7)]

        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        measure = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        measure.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
        if not measure(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.peak
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def measure(profile):
    from build_manual import build_manual
    from build_providers import build_providers
    from prepare_core import build_full

    builders = {
        "full": build_full,
        "manual": build_manual,
        "providers": lambda path: build_providers(path, {"litellm": ["openai/offline-fixture"]}),
    }
    with tempfile.TemporaryDirectory(prefix="osc-profile-") as temp:
        package = Path(temp) / "package"
        start = time.perf_counter()
        builders[profile](package)
        elapsed = time.perf_counter() - start
        files = [file for file in package.rglob("*") if file.is_file()]
        locks = {}
        for file in sorted(package.glob("requirements-*.txt")):
            locks[file.name] = len(re.findall(r"(?m)^[\w.-]+==", file.read_text(encoding="utf-8")))
        return dict(profile=profile, build_seconds=round(elapsed, 3), files=len(files),
                    package_bytes=sum(file.stat().st_size for file in files),
                    builder_peak_bytes=peak_rss_bytes(), dependency_pins=locks,
                    includes_qwen_installer=(package / "install_qwen.sh").is_file())


if __name__ == "__main__":
    if len(sys.argv) == 2:
        print(json.dumps(measure(sys.argv[1])))
    else:
        for name in ("full", "manual", "providers"):
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), name], check=True)
