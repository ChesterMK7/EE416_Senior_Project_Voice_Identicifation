"""
Timestamps: when did each thing happen, and how long did it take?

    out(message)            the same stamped line on stdout (`train` prints its conversation this way)
    log(message)            a progress line on stderr:  12:03:41.250 +0.412s  message
                            (clock time, then the time since the previous line, i.e. how long
                            the work that came just before this line took)
    timed(label)            with timed("speaker model"): ...  logs  "speaker model: 1.23 s"
    timed(label, sink, key) also stores the seconds in sink[key]
    fmt_duration(seconds)   "412 ms" / "1.84 s" / "n/a"
    clock()                 the current time, HH:MM:SS.mmm

Results (`test`) carry their own timing; see report.py. Progress lines go to stderr so stdout
stays just the results.
"""

import contextlib
import sys
import time
from datetime import datetime

_last = time.perf_counter()


def clock():
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def fmt_duration(seconds):
    if seconds is None:
        return "n/a"
    return f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.2f} s"


def log(message=""):
    """Print a stamped progress line to stderr. Blank messages are ignored."""
    global _last
    lines = str(message).strip("\n").split("\n")
    if not lines[0] and len(lines) == 1:
        return
    now = time.perf_counter()
    stamp = f"{clock()} +{now - _last:7.3f}s  "
    _last = now
    sys.stderr.write(stamp + lines[0] + "\n" + "".join(" " * len(stamp) + l + "\n" for l in lines[1:]))
    sys.stderr.flush()


def out(message=""):
    """Print a stamped line to stdout, sharing log()'s timeline. Blank lines around a message are kept."""
    global _last
    text = str(message)
    body = text.strip("\n")
    lead, trail = len(text) - len(text.lstrip("\n")), len(text) - len(text.rstrip("\n"))
    if not body:
        sys.stdout.write("\n" * max(1, lead))
        sys.stdout.flush()
        return
    now = time.perf_counter()
    stamp = f"{clock()} +{now - _last:7.3f}s  "
    _last = now
    lines = body.split("\n")
    sys.stdout.write(
        "\n" * lead + stamp + lines[0] + "\n" + "".join(" " * len(stamp) + l + "\n" for l in lines[1:]) + "\n" * trail
    )
    sys.stdout.flush()


@contextlib.contextmanager
def timed(label, sink=None, key=None):
    """Time a block. Logs '<label>: <duration>' when it ends ('failed after' if it raised)."""
    start = time.perf_counter()
    try:
        yield
    except BaseException:
        log(f"{label}: failed after {fmt_duration(time.perf_counter() - start)}")
        raise
    seconds = time.perf_counter() - start
    if sink is not None:
        sink[key or label] = seconds
    log(f"{label}: {fmt_duration(seconds)}")
