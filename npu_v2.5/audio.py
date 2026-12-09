"""
Audio in and out of the program: microphone capture, WAV files, and clip checks.

Everything here is mono float32 at SAMPLE_RATE (16 kHz), which is what the models need.
The microphone's own rate is converted to 16 kHz by mic_resample (Resampler, native_rate);
open_mic() is the ONE place that does it, so every clip that leaves this file is already 16 kHz.

sounddevice (PortAudio) is imported on first use, so WAV-only work doesn't need a sound card.
"""

import contextlib
import math
import os
import sys
import wave

import numpy as np

from config import (
    CLIP_LEVEL,
    MAX_CLIPPED_FRACTION,
    MIN_ACCEPTABLE_SNR_DB,
    MIN_DURATION,
    MIN_RMS_NORMAL,
    MIN_RMS_WHISPER,
    SAMPLE_RATE,
    TRIM_FRAME_SECONDS,
    TRIM_LEVEL,
    TRIM_MARGIN_SECONDS,
    TRIM_MIN_SECONDS,
)

_sd = None


def get_sd():
    """The sounddevice module. Raises RuntimeError if the package or PortAudio is missing."""
    global _sd
    if _sd is None:
        try:
            import sounddevice
        except (ImportError, OSError) as e:  # OSError = PortAudio itself is missing
            raise RuntimeError(f"This needs the 'sounddevice' package and PortAudio ({e}).") from e
        _sd = sounddevice
    return _sd


# --- speaker output ---
# PortAudio/ALSA only accept the rates the sound card supports, and a Piper voice is usually
# 16 kHz or 22.05 kHz. Rather than letting the first play() fail (which prints three lines of
# "paInvalidSampleRate" from C code), the rate is probed once, quietly, then the audio is
# resampled to it before playing.


@contextlib.contextmanager
def quiet_stderr():
    """Silence C-level stderr (PortAudio/ALSA print failed probes straight to file descriptor 2)."""
    try:
        fd = sys.stderr.fileno()
        sys.stderr.flush()
        saved = os.dup(fd)
    except (AttributeError, ValueError, OSError):
        yield
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, fd)
        yield
    finally:
        os.dup2(saved, fd)
        os.close(saved)
        os.close(devnull)


def resample(x, src, dst):
    """Mono float32 `x` from `src` Hz to `dst` Hz (scipy's polyphase filter if present, else FFT)."""
    x = np.asarray(x, dtype=np.float32)
    src, dst = int(src), int(dst)
    if src == dst or len(x) == 0:
        return x
    try:
        from scipy.signal import resample_poly

        g = math.gcd(src, dst)
        return np.asarray(resample_poly(x, dst // g, src // g), dtype=np.float32)
    except ImportError:
        pass
    n_out = int(round(len(x) * dst / src))
    out = np.fft.irfft(np.fft.rfft(x), n=n_out) * (n_out / len(x))  # band-limited, no aliasing
    return out.astype(np.float32)


_output_settings = {}


def output_settings(src_rate):
    """(rate, channels) the default sound output accepts for audio made at `src_rate`; probed once."""
    if src_rate in _output_settings:
        return _output_settings[src_rate]
    sd = get_sd()
    candidates = [int(src_rate)]
    with contextlib.suppress(Exception):
        candidates.append(int(sd.query_devices(kind="output")["default_samplerate"]))
    candidates += [48000, 44100, 32000, 22050, 16000, 8000]
    chosen = None
    for rate in dict.fromkeys(candidates):  # in order, no repeats
        for channels in (1, 2):
            try:
                with quiet_stderr():
                    sd.check_output_settings(samplerate=rate, channels=channels, dtype="float32")
            except Exception:
                continue
            chosen = (rate, channels)
            break
        if chosen:
            break
    _output_settings[src_rate] = chosen or (int(src_rate), 1)
    return _output_settings[src_rate]


def play(samples, rate):
    """Start playing mono float32 audio made at `rate` Hz (non-blocking; sd.wait()/sd.stop() apply)."""
    sd = get_sd()
    target, channels = output_settings(rate)
    samples = resample(samples, rate, target)
    if channels > 1:
        samples = np.repeat(samples[:, np.newaxis], channels, axis=1)
    try:
        sd.play(samples, target)
    except Exception:
        _output_settings.pop(rate, None)  # the device changed under us: probe again next time
        raise


# --- microphone ---


def open_mic(on_audio, block_seconds=None):
    """
    An (unstarted) input stream that calls `on_audio(block)` with 1-D float32 blocks at 16 kHz.

    The mic runs at its native rate and mic_resample converts each block to SAMPLE_RATE.
    Use it as `with open_mic(...):` or call .start() / .stop() / .close().
    """
    sd = get_sd()
    from mic_resample import Resampler, native_rate

    native = native_rate()
    rs = Resampler(native)

    def callback(indata, frame_count, time_info, status):
        if status:
            print(f"  [mic status: {status}]", file=sys.stderr)
        out = np.asarray(rs(indata[:, 0]), dtype=np.float32).reshape(-1)
        if len(out):
            on_audio(out)

    kwargs = {"blocksize": int(block_seconds * native)} if block_seconds else {}
    return sd.InputStream(samplerate=native, channels=1, dtype="float32", callback=callback, **kwargs)


def record_clip(prompt="press ENTER to start recording"):
    """
    Capture one microphone take (ENTER to start, ENTER to stop).

    Retries on failure to open the input stream, empty capture, or capture shorter than
    MIN_DURATION, so the caller always ends up with a usable array.

    Returns:
        float32 numpy array
    """
    get_sd()  # a missing sound library is fatal, not something to retry forever
    while True:
        input(prompt)
        frames = []
        try:
            stream = open_mic(frames.append)
            stream.start()
        except Exception as e:
            print(f"  Could not open microphone: {e}")
            print("  Check your audio device and try again.\n")
            continue

        print("  Recording... press ENTER to stop.")
        input()
        stream.stop()
        stream.close()

        if not frames:
            print("  No audio captured, try again.\n")
            continue

        audio = np.concatenate(frames).flatten()
        duration = len(audio) / SAMPLE_RATE
        if duration < MIN_DURATION:
            print(f"  Only {duration:.2f}s captured, that's too short — try again.\n")
            continue

        return audio


def record_take(volume):
    """Record one enrollment take (ENTER flow), looping until a clean one is captured."""
    min_rms = MIN_RMS_WHISPER if volume == "whisper" else MIN_RMS_NORMAL

    while True:
        audio = record_clip()
        issues = check_audio_quality(audio, min_rms)

        if issues:
            print("  Quality check failed:")
            for issue in issues:
                print(f"    - {issue}")
            print("  Let's try that take again.\n")
            continue

        print(f"  Captured ({len(audio) / SAMPLE_RATE:.2f}s)\n")
        return audio


# --- WAV files ---


def read_wav(path):
    """16-bit PCM WAV -> mono float32 at 16 kHz (linear resampling if needed)."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM WAV is supported")
        rate, channels = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        n = int(len(data) * SAMPLE_RATE / rate)
        data = np.interp(np.linspace(0, len(data) - 1, n), np.arange(len(data)), data).astype(np.float32)
    return data


def write_wav(path, audio):
    """Save mono float audio in [-1, 1] as a 16-bit PCM WAV at SAMPLE_RATE."""
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())


# --- judging a clip ---


def check_audio_quality(audio, min_rms):
    """Return a list of human-readable problems with a clip (empty list = fine)."""
    issues = []
    rms = float(np.sqrt(np.mean(audio**2)))
    clipped_fraction = float(np.mean(np.abs(audio) >= CLIP_LEVEL))

    if rms < min_rms:
        issues.append(f"too quiet (rms={rms:.4f}, need >= {min_rms:.4f})")
    if clipped_fraction > MAX_CLIPPED_FRACTION:
        issues.append(f"clipping detected ({clipped_fraction * 100:.2f}% of samples)")
    return issues


def estimate_snr(audio):
    """Rough signal-to-noise in dB: the loudest half of the 20 ms frames vs. the quietest tenth."""
    frame_len = int(0.02 * SAMPLE_RATE)
    energies = np.sort(
        [np.mean(audio[i : i + frame_len] ** 2) for i in range(0, len(audio) - frame_len, frame_len)]
    )
    if len(energies) == 0:
        return 0.0
    noise_floor = np.mean(energies[: max(1, len(energies) // 10)])
    signal_energy = np.mean(energies[len(energies) // 2 :])
    return 100.0 if noise_floor <= 1e-12 else float(10 * np.log10(signal_energy / noise_floor))


def quality_report(audio, min_rms=MIN_RMS_WHISPER):
    """
    Everything the test-clip gate looks at, as numbers plus the resulting problems.

    Returns {"rms", "min_rms", "snr_db", "min_snr_db", "issues"}; issues == [] means usable.
    Too quiet / clipped clips are reported first; the SNR check only runs on a clip that
    passed those (same order as before).
    """
    rms = float(np.sqrt(np.mean(audio**2)))
    snr = estimate_snr(audio)
    issues = check_audio_quality(audio, min_rms)
    if not issues and snr < MIN_ACCEPTABLE_SNR_DB:
        issues = [
            f"background noise too high (estimated SNR ~{snr:.1f}dB, "
            f"need >= {MIN_ACCEPTABLE_SNR_DB:.1f}dB)"
        ]
    return {
        "rms": rms,
        "min_rms": min_rms,
        "snr_db": snr,
        "min_snr_db": MIN_ACCEPTABLE_SNR_DB,
        "issues": issues,
    }


def trim_silence(audio):
    """Cut leading and trailing silence off a clip (energy based; keeps a short margin)."""
    frame = int(TRIM_FRAME_SECONDS * SAMPLE_RATE)
    n = len(audio) // frame
    if n < 5:
        return audio
    rms = np.sqrt(np.mean(np.asarray(audio[: n * frame], dtype=np.float32).reshape(n, frame) ** 2, axis=1))
    loud = np.percentile(rms, 90)
    if loud <= 1e-6:
        return audio
    voiced = np.where(rms > TRIM_LEVEL * loud)[0]
    if len(voiced) == 0:
        return audio
    margin = int(TRIM_MARGIN_SECONDS * SAMPLE_RATE)
    start = max(0, voiced[0] * frame - margin)
    end = min(len(audio), (voiced[-1] + 1) * frame + margin)
    trimmed = audio[start:end]
    return trimmed if len(trimmed) >= TRIM_MIN_SECONDS * SAMPLE_RATE else audio
