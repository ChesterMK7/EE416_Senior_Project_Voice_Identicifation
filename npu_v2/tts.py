"""
Text-to-speech: a Piper voice through sherpa-onnx, played on the default sound output.

    tts.load()      load the voice once (downloads on first use); raises RuntimeError
    tts.available() True while there is a voice
    tts.say(text)   speak, wait until done. A speaker problem only warns, then goes silent.
    tts.close()     release it

build() makes a TextToSpeech without making it the shared one (used by `download`).
"""

import contextlib

import numpy as np

from audio import get_sd
from config import MODEL_DIR, SPEECH_THREADS, TTS_MODEL, TTS_SPEAKER_ID, TTS_SPEED, _SHERPA_RELEASES
from fetch import fetch_archive
from sherpa import get_sherpa
from timing import log


class TextToSpeech:
    """Piper through sherpa-onnx; plays through the default sound output."""

    def __init__(self, engine):
        self.engine = engine

    def say(self, text, speed=None):
        generated = self.engine.generate(text, sid=TTS_SPEAKER_ID, speed=speed or TTS_SPEED)
        samples = np.asarray(generated.samples, dtype=np.float32)
        rate = generated.sample_rate
        if len(samples) == 0 or not rate:
            raise RuntimeError(
                "the voice produced no audio for that text (a sherpa-onnx version that can't "
                "phonemize this voice? try: pip install 'sherpa-onnx<2')"
            )
        sd = get_sd()
        try:
            sd.play(samples, rate)
        except Exception:  # some sound cards refuse the voice's native rate: resample and retry
            target = int(sd.query_devices(kind="output")["default_samplerate"])
            samples = np.interp(
                np.linspace(0, len(samples) - 1, int(len(samples) * target / rate)),
                np.arange(len(samples)), samples,
            ).astype(np.float32)
            sd.play(samples, target)

    def check(self):
        """Make sure the voice really can speak (a voice can load fine and still be silent)."""
        generated = self.engine.generate("ok", sid=TTS_SPEAKER_ID, speed=TTS_SPEED)
        if len(generated.samples) == 0 or not generated.sample_rate:
            raise RuntimeError(
                "it loaded but produces no audio (a sherpa-onnx version that can't phonemize "
                "this voice? try: pip install 'sherpa-onnx<2')"
            )

    def wait(self):
        get_sd().wait()

    def stop(self):
        get_sd().stop()

    def close(self):
        self.engine = None


def build():
    """Load the Piper text-to-speech voice (downloads on first use). Raises RuntimeError."""
    sherpa_onnx = get_sherpa()
    log(f"Loading text-to-speech voice ({TTS_MODEL})...")
    folder = MODEL_DIR / "piper" / TTS_MODEL
    try:
        fetch_archive(
            f"{_SHERPA_RELEASES}/tts-models/{TTS_MODEL}.tar.bz2",
            folder,
            keep=lambda n: not n.endswith("MODEL_CARD"),
        )
        onnx_files = sorted(folder.glob("*.onnx"))
        if not onnx_files:
            raise RuntimeError(f"no .onnx voice in {folder}")
        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(onnx_files[0]),
                    tokens=str(folder / "tokens.txt"),
                    data_dir=str(folder / "espeak-ng-data"),
                ),
                num_threads=SPEECH_THREADS,
                provider="cpu",
            )
        )
        engine = sherpa_onnx.OfflineTts(config)
        voice = TextToSpeech(engine)
        voice.check()
    except Exception as e:
        raise RuntimeError(f"Could not load voice '{TTS_MODEL}': {e}") from e
    log("Voice loaded.\n")
    return voice


# --- the shared instance the rest of the program uses ---

_current = None


def load():
    """Load the shared voice. Raises RuntimeError (and stays unavailable)."""
    global _current
    _current = build()
    return _current


def available():
    return _current is not None


def say(text):
    """Speak `text` if there is a voice. A speaker problem only warns, then goes silent."""
    global _current
    if _current is None:
        return
    try:
        _current.say(text, speed=None)
        _current.wait()
    except KeyboardInterrupt:
        _current.stop()
        raise
    except Exception as e:
        log(f"(could not speak, continuing silently: {e})")
        with contextlib.suppress(Exception):
            _current.close()
        _current = None


def close():
    global _current
    if _current is not None:
        with contextlib.suppress(Exception):
            _current.close()
        _current = None
