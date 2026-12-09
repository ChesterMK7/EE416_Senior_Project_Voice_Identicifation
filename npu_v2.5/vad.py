"""
Voice-activity detection: is someone talking right now?

    vad.load()          get ready (downloads the Silero model on first use)
    vad.new_vad()       a fresh detector: .accept_waveform(block), .is_speech_detected()
    vad.fetch_model()   just download the Silero model (the `download` mode uses this)

The detector is Silero VAD through sherpa-onnx. If that isn't available (no sherpa-onnx, or the
model can't be downloaded) a simple loudness detector is used instead, with a warning, so
hands-free listening still works; it is cruder in a noisy room.
"""


import numpy as np

from config import (
    ENERGY_VAD_RATIO,
    LISTEN_MAX_SECONDS,
    MIN_RMS_WHISPER,
    MODEL_DIR,
    SAMPLE_RATE,
    USE_INT8_VAD,
    VAD_INT8_URL,
    VAD_THRESHOLD,
    VAD_URL,
)
from fetch import download
from sherpa import get_sherpa
from timing import log

# The same file the speech-to-text download has always used, so an existing copy is reused.
VAD_FLOAT_PATH = MODEL_DIR / "whisper" / "silero_vad.onnx"
VAD_INT8_PATH = MODEL_DIR / "whisper" / "silero_vad.int8.onnx"
VAD_PATH = VAD_FLOAT_PATH  # what new_vad() loads; fetch_model() may switch it to the int8 file

_loaded = False
_silero_ready = False


def fetch_model():
    """Download the Silero VAD model if it isn't there yet. Raises RuntimeError."""
    global VAD_PATH
    if USE_INT8_VAD:
        try:
            if not VAD_INT8_PATH.exists():
                download([VAD_INT8_URL], VAD_INT8_PATH, min_bytes=100_000, what="int8 voice-activity model")
            VAD_PATH = VAD_INT8_PATH
            return VAD_PATH
        except RuntimeError as e:
            log(f"WARNING: {e}\nUsing the float voice-activity model instead.\n")
    VAD_PATH = VAD_FLOAT_PATH
    if not VAD_PATH.exists():
        download([VAD_URL], VAD_PATH, min_bytes=100_000, what="voice-activity model")
    return VAD_PATH


class EnergyVad:
    """
    Fallback detector: a block is speech when it is clearly louder than the quietest recent
    blocks (a slowly rising noise-floor estimate) and at least as loud as MIN_RMS_WHISPER (the
    quietest clip the quality gate accepts, so what it hears can then be judged).
    """

    def __init__(self):
        self.noise = MIN_RMS_WHISPER / ENERGY_VAD_RATIO
        self.speech = False

    def accept_waveform(self, block):
        rms = float(np.sqrt(np.mean(np.square(np.asarray(block, dtype=np.float32)))))
        self.noise = max(1e-6, min(self.noise * 1.01, rms))  # falls at once, rises slowly
        self.speech = rms >= max(MIN_RMS_WHISPER, ENERGY_VAD_RATIO * self.noise)

    def is_speech_detected(self):
        return self.speech


def load():
    """Prepare the detector. Never raises: falls back to the loudness detector with a warning."""
    global _loaded, _silero_ready
    if _loaded:
        return
    _loaded = True
    try:
        get_sherpa()
        fetch_model()
        _silero_ready = True
    except RuntimeError as e:
        log(f"WARNING: {e}\nUsing a simple loudness detector to hear when someone starts and "
              f"stops talking.\n")


def new_vad(buffer_seconds=LISTEN_MAX_SECONDS + 5):
    """A fresh detector for one listening session."""
    load()
    if not _silero_ready:
        return EnergyVad()
    sherpa_onnx = get_sherpa()
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(VAD_PATH)
    cfg.silero_vad.threshold = VAD_THRESHOLD
    cfg.silero_vad.min_silence_duration = 0.25
    cfg.silero_vad.min_speech_duration = 0.25
    cfg.silero_vad.window_size = 512
    cfg.sample_rate = SAMPLE_RATE
    cfg.num_threads = 1
    return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=buffer_seconds)
