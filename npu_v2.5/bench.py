"""
bench: time every stage on this machine, so the numbers come from the board itself.

    [cpu] / [npu]   the speaker model on one 300-frame (3 s) window
    [features]      Kaldi fbank for a 4 s clip
    [vad]           the voice-activity detector, per 100 ms block of microphone audio
    [tts]           Piper: time to generate a spoken sentence, how long it plays, and for the welcome
                    the whole interaction (wait for sound + playback) with and without the clip cache
    [stt]           Whisper: time to transcribe that sentence, with the words it heard

Lines are `[stage] ...: median N ms`. Missing speech models are skipped, not fatal.
"""

import time

import numpy as np

import stt
import tts
import vad
from config import (BENCH_RUNS, NPU_FRAMES, NPU_PROVIDER, NUM_MEL_BINS, SAMPLE_RATE,
                    TTS_CACHE, TTS_SPEAKER_ID, TTS_SPEED)
from features import FEATURE_BACKEND, compute_fbank
from speaker import load_model
from timing import log

SENTENCE = "Please say: open sesame, let me in."


def _median_ms(function, runs=BENCH_RUNS):
    """Median wall time of `function()` in milliseconds, after one warm-up call."""
    function()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        function()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times)), min(times)


def _ms(ms):
    return f"{ms:.1f} ms" if ms < 10 else f"{ms:.0f} ms"


def _bench_welcome(voice):
    """
    The welcome as the person experiences it: how long until sound starts, and until it has
    finished playing. Compares making the whole line every time with the real path (cached clips).
    """
    pieces = tts.allowed_pieces("Mary_Ann")
    label = tts.person_label("Mary_Ann")
    name_piece = next(p for p in pieces if label in p)
    text = " ".join(pieces)

    def make(t):
        out = voice.engine.generate(t, sid=TTS_SPEAKER_ID, speed=TTS_SPEED)
        return np.asarray(out.samples, dtype=np.float32), int(out.sample_rate)

    samples, rate = make(text)
    play_whole = len(samples) / rate
    synth_ms, _ = _median_ms(lambda: make(text), 3)
    name_ms, _ = _median_ms(lambda: make(name_piece), 3)
    clips = [make(p) for p in pieces]
    joined, join_rate = tts.join_clips(clips)
    play_pieces = len(joined) / join_rate
    join_ms, _ = _median_ms(lambda: tts.join_clips(clips), 50)

    print(f"[tts] welcome: {text!r} plays for {play_pieces:.2f} s; as pieces a new person costs "
          f"{name_ms:.0f} ms to make (name only), and joining the clips takes {join_ms:.2f} ms")
    rows = [("synthesize the whole line every time", synth_ms, play_whole)]
    if TTS_CACHE:
        # the real path: voice.synthesize reads each clip from the WAV cache (the first call renders and stores it)
        returning_ms, _ = _median_ms(lambda: tts.join_clips([voice.synthesize(p) for p in pieces]), 20)

        def new_person():
            return tts.join_clips([make(p) if p == name_piece else voice.synthesize(p) for p in pieces])

        new_ms, _ = _median_ms(new_person, 3)
        rows += [("returning person (all clips cached)", returning_ms, play_pieces),
                 ("new person (only the name is made)", new_ms, play_pieces)]
    else:
        print("[tts] welcome: config.TTS_CACHE is False, so every line is made on the spot")
    base_total = synth_ms / 1000 + play_whole
    for name, wait_ms, play in rows:
        total = wait_ms / 1000 + play
        note = "" if wait_ms == synth_ms else f"   ({synth_ms / wait_ms:.0f}x sooner, {base_total - total:.2f} s less overall)"
        print(f"[tts]   {name:<38} sound starts after {_ms(wait_ms):>8}, "
              f"plays {play:.2f} s, done after {total:.2f} s{note}")
    print()


def npu_coverage(path):
    """How much of this int8 model the NPU provider takes, from the provider's own log."""
    import onnxruntime as ort

    from npu_info import create_session

    if NPU_PROVIDER not in ort.get_available_providers():
        return "no NPU provider here"
    try:
        _, summary = create_session(ort, path, ort.SessionOptions(), [NPU_PROVIDER, "CPUExecutionProvider"])
    except Exception as e:  # noqa: BLE001
        return f"could not load: {e}"
    return summary or "the provider reported nothing (everything supported, or no log)"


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
        print(f"[{backend}] {length} frames: median {median:.1f} ms, min {best:.1f} ms over {BENCH_RUNS} runs")
        if backend == "npu":
            from speaker import npu_model_path
            print(f"[npu] coverage: {npu_coverage(npu_model_path())}")
        print()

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
        if hasattr(voice.engine, "dec"):  # the int8 vocoder is in use
            import tts_split
            from config import MODEL_DIR, TTS_MODEL
            files = sorted(f for f in (MODEL_DIR / "piper" / TTS_MODEL).glob("*.onnx") if f.name.count(".") == 1)
            print(f"[tts] vocoder on the NPU: {npu_coverage(tts_split.dec_path(files[0]))} "
                  f"(only config.TTS_INT8_STAGES are int8, so some float ops are expected)")
        else:
            print("[tts] runs on the CPU (config.USE_NPU_TTS = False: the int8 vocoder was too noisy)")
        generated = voice.engine.generate(SENTENCE, sid=TTS_SPEAKER_ID, speed=TTS_SPEED)
        seconds = len(generated.samples) / generated.sample_rate
        median, _ = _median_ms(lambda: voice.engine.generate(SENTENCE, sid=TTS_SPEAKER_ID, speed=TTS_SPEED), 3)
        print(f"[tts] {seconds:.2f} s of speech: generated in median {median:.0f} ms "
              f"(real-time factor {median / 1000 / seconds:.2f}); "
              f"made on the spot, sound starts after {median:.0f} ms and is done after {median / 1000 + seconds:.2f} s\n")
        _bench_welcome(voice)
        samples = np.asarray(generated.samples, dtype=np.float32)
        ratio = SAMPLE_RATE / generated.sample_rate
        speech = np.interp(np.linspace(0, len(samples) - 1, int(len(samples) * ratio)),
                           np.arange(len(samples)), samples).astype(np.float32)
        voice.close()
    except RuntimeError as e:
        print(f"[tts] skipped: {e}\n")

    try:
        recognizer = stt.build(args.stt_model)
        if getattr(recognizer, "npu", False):
            import stt_ctc
            print(f"[stt] coverage: {npu_coverage(stt_ctc.npu_model_path('citrinet-512'))}")
        elif args.stt_model in ("auto", "tiny.en", "base.en", "small.en"):
            print("[stt] Whisper runs on the CPU (its decoder can't run on the NPU); "
                  "--stt-model citrinet-512 uses the NPU")
        if speech is None:
            print("[stt] skipped: no speech to transcribe (the text-to-speech voice is missing)\n")
        else:
            clip = np.concatenate([np.zeros(SAMPLE_RATE, np.float32), speech, np.zeros(SAMPLE_RATE, np.float32)])
            heard = recognizer.transcribe(clip)
            median, _ = _median_ms(lambda: recognizer.transcribe(clip), 3)
            print(f"[stt] {len(clip) / SAMPLE_RATE:.2f} s clip, {args.stt_model}: median {median:.0f} ms, "
                  f"heard: {heard!r}\n")
        recognizer.close()
    except RuntimeError as e:
        print(f"[stt] skipped: {e}\n")
    log("bench done")
    return 0
