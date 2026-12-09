import numpy as np

TARGET = 16000


def native_rate():
    import sounddevice as sd
    try:
        return int(sd.query_devices(kind="input")["default_samplerate"])
    except Exception:
        return TARGET


class Resampler:
    """Streaming resampler: native-rate mono blocks in, 16 kHz blocks out."""

    def __init__(self, native):
        self.step = native / TARGET
        self.buf = np.zeros(0, dtype=np.float32)
        self.pos = 0.0

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float32)
        if self.step == 1.0:
            return x
        self.buf = np.concatenate([self.buf, x])
        last = len(self.buf) - 1
        if last < self.pos:
            return np.zeros(0, dtype=np.float32)
        n = int((last - self.pos) / self.step) + 1
        idx = self.pos + self.step * np.arange(n)
        out = np.interp(idx, np.arange(len(self.buf)), self.buf).astype(np.float32)
        nxt = self.pos + self.step * n
        used = int(nxt)
        self.buf = self.buf[used:]
        self.pos = nxt - used
        return out
