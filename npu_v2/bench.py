"""
bench: time every stage on this machine, so the numbers come from the board itself.

    [cpu] / [npu]   the speaker model on one 300-frame (3 s) window
    [features]      Kaldi fbank for a 4 s clip
    [vad]           the voice-activity detector, per 100 ms block of microphone audio
    [tts]           Piper: time to generate a spoken sentence, and how long that sentence plays
    [stt]           Whisper: time to transcribe that sentence, with the words it heard

Lines are `[stage] ...: median N ms`. Missing speech models are skipped, not fatal.
"""

import time

import numpy as np

import config
import stt
import tts
import vad
from config import BENCH_RUNS, NPU_FRAMES, NUM_MEL_BINS, SAMPLE_RATE
from features import FEATURE_BACKEND, compute_fbank
from speaker import load_model
from timing import log

SENTENCE = "Please say: open sesame, let me in."
# the voice settings the program speaks with, the same as the v2.5 bench uses, so the audio that is
# generated here (and then heard by the STT) is the same in every version; if this version's config
# has no such setting, v2.5's values (speaker 0, speed 1.15) are used
VOICE_SPEAKER = getattr(config, "TTS_SPEAKER_ID", 0)
VOICE_SPEED = getattr(config, "TTS_SPEED", 1.15)


def _median_ms(function, runs=BENCH_RUNS):
    """Median wall time of `function()` in milliseconds, after one warm-up call."""
    function()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        function()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times)), min(times)


def run_bench(args):
    """Time the speaker model on each backend, then each other stage that is available here."""
    import onnxruntime as ort

    print(f"onnxruntime {ort.__version__}, providers: {ort.get_available_providers()}\n")
    for backend in ("cpu", "npu"):
        try:
            model = load_model(backend)
        except RuntimeError as e:
            print(f"[{backend}] skipped: {e}\n")
            continue
        length = model.frames or NPU_FRAMES
        chunk = np.random.default_rng(0).standard_normal((length, NUM_MEL_BINS)).astype(np.float32)
        median, best = _median_ms(lambda: model.run(chunk))
        print(f"[{backend}] {length} frames: median {median:.1f} ms, min {best:.1f} ms over {BENCH_RUNS} runs\n")

    audio = np.random.default_rng(1).normal(0, 0.05, 4 * SAMPLE_RATE).astype(np.float32)
    median, _ = _median_ms(lambda: compute_fbank(audio))
    print(f"[features] fbank for a 4 s clip ({FEATURE_BACKEND}): median {median:.1f} ms\n")

    try:
        vad.load()
        block = np.random.default_rng(2).normal(0, 0.05, SAMPLE_RATE // 10).astype(np.float32)
        detector = vad.new_vad()
        median, _ = _median_ms(lambda: (detector.accept_waveform(block), detector.is_speech_detected()), 50)
        print(f"[vad] per 100 ms block: median {median:.2f} ms\n")
    except Exception as e:
        print(f"[vad] skipped: {e}\n")

    speech = None
    try:
        voice = tts.build()
        generated = voice.engine.generate(SENTENCE, sid=VOICE_SPEAKER, speed=VOICE_SPEED)
        seconds = len(generated.samples) / generated.sample_rate
        median, _ = _median_ms(lambda: voice.engine.generate(SENTENCE, sid=VOICE_SPEAKER, speed=VOICE_SPEED), 3)
        print(f"[tts] {seconds:.2f} s of speech: generated in median {median:.0f} ms "
              f"(real-time factor {median / 1000 / seconds:.2f})\n")
        samples = np.asarray(generated.samples, dtype=np.float32)
        ratio = SAMPLE_RATE / generated.sample_rate
        speech = np.interp(np.linspace(0, len(samples) - 1, int(len(samples) * ratio)),
                           np.arange(len(samples)), samples).astype(np.float32)
        voice.close()
    except RuntimeError as e:
        print(f"[tts] skipped: {e}\n")

    try:
        recognizer = stt.build(args.stt_model)
        if speech is None:
            print("[stt] skipped: no speech to transcribe (the text-to-speech voice is missing)\n")
        else:
            clip = np.concatenate([np.zeros(SAMPLE_RATE, np.float32), speech, np.zeros(SAMPLE_RATE, np.float32)])
            heard = recognizer.transcribe(clip)
            median, _ = _median_ms(lambda: recognizer.transcribe(clip), 3)
            print(f"[stt] {len(clip) / SAMPLE_RATE:.2f} s clip, whisper {args.stt_model}: median {median:.0f} ms, "
                  f"heard: {heard!r}\n")
        recognizer.close()
    except RuntimeError as e:
        print(f"[stt] skipped: {e}\n")
    log("bench done")
    return 0
