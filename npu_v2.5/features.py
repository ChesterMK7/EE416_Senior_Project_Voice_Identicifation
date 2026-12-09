"""
Features: WeSpeaker takes 80-dim Kaldi fbank, not raw audio.

compute_fbank -> normalise / make_chunks. Uses kaldi_native_fbank when installed; the numpy
code below gives the same features if it isn't.
"""

import numpy as np

from config import (
    CHUNK_HOP_FRACTION,
    FRAME_LENGTH_MS,
    FRAME_SHIFT_MS,
    MAX_CHUNKS,
    MIN_FRAMES,
    NUM_MEL_BINS,
    SAMPLE_RATE,
)

try:  # optional: the numpy code below gives the same features if this isn't installed
    import kaldi_native_fbank as _knf
except ImportError:
    _knf = None

FEATURE_BACKEND = "kaldi-native-fbank" if _knf is not None else "numpy"


# --- numpy implementation of torchaudio.compliance.kaldi.fbank (WeSpeaker's recipe) ---

_mel_cache = {}


def _mel_banks(n_fft, num_bins, sample_rate, low_freq=20.0, high_freq=None):
    key = (n_fft, num_bins, sample_rate)
    if key in _mel_cache:
        return _mel_cache[key]
    high_freq = sample_rate / 2.0 if high_freq is None else high_freq

    def mel(f):
        return 1127.0 * np.log(1.0 + f / 700.0)

    n_bins = n_fft // 2  # Kaldi leaves the Nyquist bin out
    bin_width = sample_rate / n_fft
    mel_low, mel_high = mel(low_freq), mel(high_freq)
    delta = (mel_high - mel_low) / (num_bins + 1)
    mels = mel(bin_width * np.arange(n_bins))
    banks = np.zeros((num_bins, n_bins), dtype=np.float32)
    for i in range(num_bins):
        left = mel_low + i * delta
        center = left + delta
        right = left + 2 * delta
        up = (mels - left) / (center - left)
        down = (right - mels) / (right - center)
        banks[i] = np.maximum(0.0, np.minimum(up, down))
    _mel_cache[key] = banks
    return banks


def _fbank_numpy(samples):
    """samples: float32 array scaled to int16 range. Returns (frames, 80) log-mel features."""
    frame_len = int(SAMPLE_RATE * FRAME_LENGTH_MS / 1000)  # 400
    shift = int(SAMPLE_RATE * FRAME_SHIFT_MS / 1000)  # 160
    n = len(samples)
    if n < frame_len:
        return np.zeros((0, NUM_MEL_BINS), dtype=np.float32)
    n_frames = 1 + (n - frame_len) // shift
    idx = np.arange(frame_len)[None, :] + shift * np.arange(n_frames)[:, None]
    frames = samples[idx].astype(np.float64)
    frames -= frames.mean(axis=1, keepdims=True)  # remove DC offset
    prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = frames - 0.97 * prev  # pre-emphasis
    window = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(frame_len) / (frame_len - 1))
    frames *= window
    n_fft = 512
    power = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2
    banks = _mel_banks(n_fft, NUM_MEL_BINS, SAMPLE_RATE)
    mel_energy = power[:, : n_fft // 2] @ banks.T
    return np.log(np.maximum(mel_energy, np.finfo(np.float32).eps)).astype(np.float32)


def _fbank_knf(samples):
    opts = _knf.FbankOptions()
    opts.frame_opts.samp_freq = SAMPLE_RATE
    opts.frame_opts.frame_length_ms = FRAME_LENGTH_MS
    opts.frame_opts.frame_shift_ms = FRAME_SHIFT_MS
    opts.frame_opts.dither = 0.0
    opts.frame_opts.window_type = "hamming"
    opts.frame_opts.snip_edges = True
    opts.mel_opts.num_bins = NUM_MEL_BINS
    opts.energy_floor = 0.0
    opts.use_energy = False
    fbank = _knf.OnlineFbank(opts)
    fbank.accept_waveform(SAMPLE_RATE, samples.tolist())
    fbank.input_finished()
    n = fbank.num_frames_ready
    if n == 0:
        return np.zeros((0, NUM_MEL_BINS), dtype=np.float32)
    return np.stack([fbank.get_frame(i) for i in range(n)]).astype(np.float32)


def compute_fbank(audio, use_numpy=False):
    """
    Raw 80-dim Kaldi fbank (no mean normalisation yet) of mono 16 kHz float audio in [-1, 1].

    Samples are scaled to int16 range first, as WeSpeaker does. Returns (frames, 80).
    Raises ValueError if the audio is too short.
    """
    samples = np.asarray(audio, dtype=np.float32) * 32768.0
    feats = _fbank_numpy(samples) if (use_numpy or _knf is None) else _fbank_knf(samples)
    if len(feats) < MIN_FRAMES:
        raise ValueError(f"Audio too short to analyse ({len(feats)} feature frames)")
    return feats


def normalise(feats):
    """Cepstral mean normalisation over time (what WeSpeaker applies before the network)."""
    return feats - feats.mean(axis=0, keepdims=True)


def make_chunks(feats, length):
    """
    Cut (frames, 80) features into (n, length, 80) fixed-size, mean-normalised chunks.

    * shorter than `length`: the clip is repeated to fill one chunk
    * longer: overlapping chunks (MAX_CHUNKS at most, spread evenly, last one flush with the end)
    """
    n = len(feats)
    if n <= length:
        chunks = [feats[np.arange(length) % n]]
    else:
        hop = max(1, int(length * CHUNK_HOP_FRACTION))
        starts = list(range(0, n - length + 1, hop))
        if starts[-1] + length < n:
            starts.append(n - length)
        if len(starts) > MAX_CHUNKS:
            starts = [starts[i] for i in np.linspace(0, len(starts) - 1, MAX_CHUNKS).round().astype(int)]
        chunks = [feats[s : s + length] for s in starts]
    return np.stack([normalise(c) for c in chunks]).astype(np.float32)
