"""
bench: time every stage on this machine, so the numbers come from the board itself.

Standalone benchmark for npu_v1. It imports voice_id.py and uses its own loaders and settings;
voice_id.py is not changed (its built-in `python voice_id.py bench` still times only the speaker model).

    python bench.py [--stt-model tiny.en|base.en|small.en]

    [cpu] / [npu]   the speaker model on one 300-frame (3 s) window
    [features]      Kaldi fbank for a 4 s clip
    [vad]           the voice-activity detector, per 100 ms block of microphone audio
    [tts]           Piper: time to generate a spoken sentence, and how long that sentence plays
    [stt]           Whisper: time to transcribe that sentence, with the words it heard

Lines are `[stage] ...: median N ms`. Missing speech models are skipped, not fatal.

The spoken sentence, voice, speaker and speed are the same as in the v2 / v2.5 benches, so the audio
that is generated and then heard by the speech-to-text is the same in every version.
"""

import argparse
import sys
import time

import numpy as np

import voice_id as v

SENTENCE = "Please say: open sesame, let me in."
# the voice settings shared by every version's bench (voice_id.py itself speaks at TTS_SPEED = 1.0,
# which is why they are set here and not read from it): the same audio is made and heard in each
BENCH_TTS_SPEAKER_ID = 0
BENCH_TTS_SPEED = 1.15


def _median_ms(function, runs=v.BENCH_RUNS):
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
            model = v.load_model(backend)
        except RuntimeError as e:
            print(f"[{backend}] skipped: {e}\n")
            continue
        length = model.frames or v.NPU_FRAMES
        chunk = np.random.default_rng(0).standard_normal((length, v.NUM_MEL_BINS)).astype(np.float32)
        median, best = _median_ms(lambda: model.run(chunk))
        print(f"[{backend}] {length} frames: median {median:.1f} ms, min {best:.1f} ms over {v.BENCH_RUNS} runs\n")

    audio = np.random.default_rng(1).normal(0, 0.05, 4 * v.SAMPLE_RATE).astype(np.float32)
    median, _ = _median_ms(lambda: v.compute_fbank(audio))
    print(f"[features] fbank for a 4 s clip ({v.FEATURE_BACKEND}): median {median:.1f} ms\n")

    # the speech-to-text object also owns the voice-activity detector, so it is loaded once here
    recognizer, stt_error = None, None
    try:
        recognizer = v.load_stt(args.stt_model)
    except RuntimeError as e:
        stt_error = e

    if recognizer is None:
        print(f"[vad] skipped: {stt_error}\n")
    else:
        try:
            block = np.random.default_rng(2).normal(0, 0.05, v.SAMPLE_RATE // 10).astype(np.float32)
            detector = recognizer.new_vad()
            median, _ = _median_ms(lambda: (detector.accept_waveform(block), detector.is_speech_detected()), 50)
            print(f"[vad] per 100 ms block: median {median:.2f} ms\n")
        except Exception as e:  # noqa: BLE001
            print(f"[vad] skipped: {e}\n")

    speech = None
    try:
        voice = v.load_tts()
        generated = voice.engine.generate(SENTENCE, sid=BENCH_TTS_SPEAKER_ID, speed=BENCH_TTS_SPEED)
        seconds = len(generated.samples) / generated.sample_rate
        median, _ = _median_ms(
            lambda: voice.engine.generate(SENTENCE, sid=BENCH_TTS_SPEAKER_ID, speed=BENCH_TTS_SPEED), 3)
        print(f"[tts] {seconds:.2f} s of speech: generated in median {median:.0f} ms "
              f"(real-time factor {median / 1000 / seconds:.2f})\n")
        samples = np.asarray(generated.samples, dtype=np.float32)
        ratio = v.SAMPLE_RATE / generated.sample_rate
        speech = np.interp(np.linspace(0, len(samples) - 1, int(len(samples) * ratio)),
                           np.arange(len(samples)), samples).astype(np.float32)
        voice.close()
    except RuntimeError as e:
        print(f"[tts] skipped: {e}\n")

    if recognizer is None:
        print(f"[stt] skipped: {stt_error}\n")
    else:
        if speech is None:
            print("[stt] skipped: no speech to transcribe (the text-to-speech voice is missing)\n")
        else:
            clip = np.concatenate([np.zeros(v.SAMPLE_RATE, np.float32), speech, np.zeros(v.SAMPLE_RATE, np.float32)])
            heard = recognizer.transcribe(clip)
            median, _ = _median_ms(lambda: recognizer.transcribe(clip), 3)
            print(f"[stt] {len(clip) / v.SAMPLE_RATE:.2f} s clip, whisper {args.stt_model}: median {median:.0f} ms, "
                  f"heard: {heard!r}\n")
        recognizer.close()
    print("bench done")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="bench.py", description="Time every stage of npu_v1 on this machine.")
    parser.add_argument("--stt-model", choices=v.STT_MODEL_CHOICES, default=v.STT_MODEL,
                        help=f"speech-to-text model (default: {v.STT_MODEL})")
    args = parser.parse_args(argv)
    try:
        return run_bench(args)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
