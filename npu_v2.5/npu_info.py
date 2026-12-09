"""
What the NPU provider really took.

onnxruntime's VSINPU provider prints a warning for every op it cannot run ("Fallback unsupported
op ... to cpu") and one summary line ("number of partitions supported by VSINPU: P; number of
nodes in the graph: N; number of nodes supported by VSINPU: S") straight from C code. Those
lines are the only way to know whether a model is really accelerated, and a model split into
many partitions is slow even when most nodes are supported (each hop between NPU and CPU costs).

create_session() builds an InferenceSession while capturing that output, and returns the
session plus a one-line summary instead of the wall of warnings. Anything else the provider
printed is passed through to stderr.
"""

import contextlib
import os
import re
import sys
import tempfile
from collections import Counter

def _enable_graph_cache():
    """Ask the Vivante NPU driver to keep compiled graphs, so a model that takes minutes to compile only does so once."""
    from config import BASE_DIR, NPU_GRAPH_CACHE

    if not NPU_GRAPH_CACHE:
        return
    cache = BASE_DIR / "npu_cache"
    with contextlib.suppress(OSError):
        cache.mkdir(exist_ok=True)
    os.environ.setdefault("VIV_VX_ENABLE_CACHE_GRAPH_BINARY", "1")
    os.environ.setdefault("VIV_VX_CACHE_BINARY_GRAPH_DIR", str(cache))


_enable_graph_cache()  # before any session is created: the driver reads these when it starts

_FALLBACK = re.compile(r"Fallback unsupported op \(node_unit\)\s+(\S+)\s+to cpu")
_SUMMARY = re.compile(
    r"number of partitions supported by VSINPU:\s*(\d+);\s*number of nodes in the graph:\s*(\d+);"
    r"\s*number of nodes supported by VSINPU:\s*(\d+)"
)


def summarize(text):
    """One line from the provider's log text, or None if it said nothing about the NPU."""
    ops = Counter(_FALLBACK.findall(text))
    found = _SUMMARY.search(text)
    if not found and not ops:
        return None
    parts = []
    if found:
        partitions, nodes, supported = (int(g) for g in found.groups())
        parts.append(f"{supported} of {nodes} nodes on the NPU, in {partitions} piece{'s' if partitions != 1 else ''}")
    if ops:
        parts.append("falling back to the CPU: " + ", ".join(f"{op} x{n}" for op, n in ops.most_common()))
    return "; ".join(parts)


def _heartbeat(fd, what, every=15.0):
    """Print 'still compiling' to the REAL stderr (fd) while the provider's own output is captured."""
    import threading
    import time

    stop, started = threading.Event(), time.perf_counter()

    def beat():
        while not stop.wait(every):
            with contextlib.suppress(OSError):
                os.write(fd, f"  ... {what}: still working, {time.perf_counter() - started:.0f} s\n".encode())

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    return stop, thread


def create_session(ort, path, options, providers):
    """
    (InferenceSession, summary or None). Errors are raised exactly as onnxruntime raises them.

    The provider's output is captured to make the one-line summary, so nothing shows while the
    NPU compiles a big graph: a heartbeat line is printed every 15 s to say it is not hung.
    VOICE_ID_NPU_VERBOSE=1 skips the capture and lets the provider print everything (at verbose
    log level) as it goes: use it to see where a slow or failing compile is stuck.
    """
    if os.environ.get("VOICE_ID_NPU_VERBOSE"):
        ort.set_default_logger_severity(0)
        options.log_severity_level = 0
        return ort.InferenceSession(str(path), options, providers=providers), None
    ort.set_default_logger_severity(2)  # warnings: that is where the provider reports fallbacks
    try:
        fd = sys.stderr.fileno()
        sys.stderr.flush()
        saved = os.dup(fd)
    except (AttributeError, ValueError, OSError):
        return ort.InferenceSession(str(path), options, providers=providers), None
    stop, beat_thread = _heartbeat(saved, f"loading {os.path.basename(str(path))}")
    with tempfile.TemporaryFile(mode="w+b") as capture:
        os.dup2(capture.fileno(), fd)
        try:
            session = ort.InferenceSession(str(path), options, providers=providers)
        finally:
            stop.set()
            beat_thread.join(1)  # it must not write to the descriptor once it is closed
            os.dup2(saved, fd)
            os.close(saved)
            capture.seek(0)
            text = capture.read().decode("utf8", "replace")
    others = [ln for ln in text.splitlines() if ln.strip() and not _FALLBACK.search(ln) and not _SUMMARY.search(ln)]
    if others:
        print("\n".join(others), file=sys.stderr)
    return session, summarize(text)
