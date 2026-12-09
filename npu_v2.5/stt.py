"""
Speech-to-text: Whisper (int8) through sherpa-onnx. (Hearing when someone talks is vad.py.)

    stt.load(model_name)   load it once (downloads on first use); raises RuntimeError
    stt.available()        True once loaded
    stt.transcribe(audio)  text of a mono 16 kHz float clip
    stt.close()            release it

build() makes a SpeechToText without making it the shared one (used by `download`).
"""


import re

import numpy as np

from config import (
    MODEL_DIR,
    NPU_PROVIDER,
    SAMPLE_RATE,
    SPEECH_THREADS,
    WHISPER_FALLBACK,
    WHISPER_MAX_SECONDS,
    _SHERPA_RELEASES,
)
from fetch import fetch_archive
from sherpa import get_sherpa
from timing import log


def collapse_repeats(text, min_repeats=3):
    """
    Undo Whisper's repetition loop: a short utterance often comes back as the same few words
    over and over ("Open Sesame Open Sesame Open Sesame ..."). If the whole transcript is one
    short phrase repeated at least `min_repeats` times (the last word may be cut off), keep a
    single copy. Anything else, including a person really saying something twice, is untouched.
    """
    words = text.split()
    n = len(words)
    norm = [re.sub(r"[^a-z0-9']", "", w.lower()) for w in words]
    for period in range(1, n // min_repeats + 1):
        if all(
            norm[i] == norm[i % period] or (i == n - 1 and norm[i % period].startswith(norm[i]))
            for i in range(n)
        ):
            return " ".join(words[:period])
    return text


class SpeechToText:
    """Whisper through sherpa-onnx."""

    def __init__(self, recognizer):
        self.recognizer = recognizer

    def transcribe(self, audio):
        """Text of a mono 16 kHz float clip (first WHISPER_MAX_SECONDS of it)."""
        clip = np.asarray(audio, dtype=np.float32)[: WHISPER_MAX_SECONDS * SAMPLE_RATE]
        stream = self.recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, clip)
        self.recognizer.decode_stream(stream)
        return collapse_repeats(stream.result.text.strip())

    def close(self):
        self.recognizer = None


def resolve_model(name):
    """"auto" -> the NPU Citrinet model if it has been made and the NPU is here, else Whisper."""
    if name != "auto":
        return name
    try:
        import onnxruntime as ort

        import stt_ctc

        if NPU_PROVIDER in ort.get_available_providers() and stt_ctc.npu_model_path("citrinet-512").exists():
            return "citrinet-512"
    except ImportError:
        pass
    return WHISPER_FALLBACK


def build(model_name):
    """Load speech-to-text (downloads on first use). Raises RuntimeError."""
    requested = model_name
    model_name = resolve_model(model_name)
    if requested == "auto":
        log(f"Speech-to-text: auto -> {model_name}")
    if model_name.startswith("citrinet"):  # int8 CTC model, NPU-capable (see stt_ctc.py)
        import stt_ctc
        return stt_ctc.build(model_name)
    sherpa_onnx = get_sherpa()
    log(f"Loading speech-to-text model (whisper {model_name}, int8)...")
    folder = MODEL_DIR / "whisper" / model_name
    try:
        fetch_archive(
            f"{_SHERPA_RELEASES}/asr-models/sherpa-onnx-whisper-{model_name}.tar.bz2",
            folder,
            keep=lambda n: n.endswith(".int8.onnx") or n.endswith("tokens.txt"),
        )
    except RuntimeError as e:
        raise RuntimeError(f"Could not get the speech model '{model_name}': {e}") from e
    try:
        recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(folder / f"{model_name}-encoder.int8.onnx"),
            decoder=str(folder / f"{model_name}-decoder.int8.onnx"),
            tokens=str(folder / f"{model_name}-tokens.txt"),
            language="en",
            task="transcribe",
            num_threads=SPEECH_THREADS,
        )
    except Exception as e:
        raise RuntimeError(f"Could not load speech model at {folder}: {e}") from e
    log("Speech model loaded.\n")
    return SpeechToText(recognizer)


# --- the shared instance the rest of the program uses ---

_current = None


def load(model_name):
    """Load the shared speech-to-text model. Raises RuntimeError (and stays unavailable)."""
    global _current
    _current = build(model_name)
    return _current


def available():
    return _current is not None


def transcribe(audio):
    if _current is None:
        raise RuntimeError("speech-to-text is not loaded")
    return _current.transcribe(audio)


def close():
    global _current
    if _current is not None:
        _current.close()
        _current = None
