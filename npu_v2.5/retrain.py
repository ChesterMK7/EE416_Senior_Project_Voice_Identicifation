"""
retrain (the `tune` mode): make the int8 NPU speaker model on the board.

Records ~30 sentences from this microphone (or reuses the ones in calibration/), then
quantizes the float WeSpeaker model to a fixed-shape int8 model calibrated on that speech.
Re-enroll people afterwards: NPU and CPU profiles are kept separate.

    run_retrain()      the mode itself
    ensure_npu_model() train/check call this: on a board with the NPU but no tuned model yet,
                       tune once, automatically
"""

import argparse
import contextlib
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from audio import read_wav, record_clip, write_wav
from config import (
    AUTO_NPU_SPEECH,
    BASE_DIR,
    MIN_RMS_WHISPER,
    MODEL_DIR,
    NPU_FRAMES,
    NPU_PROVIDER,
    TTS_MODEL,
    USE_NPU_TTS,
)
from features import compute_fbank, make_chunks
from phrases import CALIB_SENTENCES
from speaker import float_model_path, npu_model_path


def ensure_npu_model(backend):
    """
    On a board with the NPU provider but no quantized model yet, tune now (once), before the
    speech models are loaded so the tuning has the RAM to itself. Never fatal in "auto":
    if tuning fails the CPU model is used.
    """
    if backend == "cpu" or npu_model_path().exists():
        return
    try:
        import onnxruntime as ort
    except ImportError:
        return
    if NPU_PROVIDER not in ort.get_available_providers():
        return
    print(
        "The NPU is available but there is no tuned model yet, so tuning now: you will read about\n"
        "30 sentences into the microphone (about 5 minutes). This happens once.\n"
    )
    default_dir = BASE_DIR / "calibration"
    tune_args = argparse.Namespace(record=0, calib_dir=str(default_dir), eval_dir=None,
                                   max_calib=300, method="minmax", per_channel=True)
    try:
        code = run_retrain(tune_args)
    except (RuntimeError, ValueError, OSError) as e:
        print(f"Tuning failed: {e}", file=sys.stderr)
        code = 1
    if code != 0 or not npu_model_path().exists():
        if backend == "npu":
            raise RuntimeError("Tuning did not produce an NPU model; see the messages above.")
        print("WARNING: tuning did not finish; using the CPU model for now.\n", file=sys.stderr)


def _failed_marker(kind):
    return MODEL_DIR / f".npu_{kind}_failed"


def _quant_tools_here():
    try:
        import onnx  # noqa: F401
        from onnxruntime.quantization import quantize_static  # noqa: F401
    except ImportError:
        return False
    return True


def ensure_npu_speech(args, want_tts, want_stt):
    """
    Make the int8 NPU versions of the speech models, once, if the NPU is here and they are missing:

      tts  Piper's vocoder (no recording needed)
      stt  Citrinet speech-to-text (uses the WAVs in calibration/, which the speaker tuning made)

    Runs before the speech models are loaded so it has the RAM to itself. Never fatal: if it
    fails, a marker file is left so it isn't retried on every run, and the CPU models are used.
    """
    if not AUTO_NPU_SPEECH or getattr(args, "backend", "auto") == "cpu":
        return
    try:
        import onnxruntime as ort
    except ImportError:
        return
    if NPU_PROVIDER not in ort.get_available_providers():
        return

    todo = []
    if want_tts and USE_NPU_TTS and not _failed_marker("tts").exists():
        voice_dir = MODEL_DIR / "piper" / TTS_MODEL
        if not any(voice_dir.glob("*.dec_npu.onnx")):
            todo.append("tts")
    if want_stt and getattr(args, "stt_model", "auto") in ("auto", "citrinet-512") \
            and not _failed_marker("stt").exists():
        import stt_ctc

        calib = BASE_DIR / "calibration"
        if not stt_ctc.npu_model_path("citrinet-512").exists() and calib.exists() and any(calib.rglob("*.wav")):
            todo.append("stt")
    if not todo:
        return

    print(f"Making the NPU versions of: {', '.join(todo)} (once; a few minutes).\n", file=sys.stderr)
    code = 0
    try:
        if _quant_tools_here():
            from quantize import run_quantize

            code = run_quantize(set(todo), argparse.Namespace(calib_dir=str(BASE_DIR / "calibration")))
        else:
            helper = BASE_DIR / "venv-quant" / "bin" / "python"
            if not helper.exists() or os.environ.get("VOICE_ID_IN_QUANT_VENV"):
                raise RuntimeError("the quantization tools (onnx, onnxruntime.quantization) are not installed")
            env = dict(os.environ, VOICE_ID_IN_QUANT_VENV="1")
            code = subprocess.call([str(helper), str(BASE_DIR / "voice_id.py"), "tune", "--models", *todo], env=env)
    except Exception as e:  # noqa: BLE001 - never fatal
        print(f"NPU speech models: {e}", file=sys.stderr)
        code = 1

    voice_dir = MODEL_DIR / "piper" / TTS_MODEL
    import stt_ctc

    made = {"tts": any(voice_dir.glob("*.dec_npu.onnx")), "stt": stt_ctc.npu_model_path("citrinet-512").exists()}
    for kind in todo:
        if made[kind]:
            _failed_marker(kind).unlink(missing_ok=True)
        else:
            with contextlib.suppress(OSError):
                MODEL_DIR.mkdir(parents=True, exist_ok=True)
                _failed_marker(kind).write_text("tuning failed; delete this file to try again\n")
            print(f"WARNING: could not make the NPU {kind} model; using the CPU one. "
                  f"Not retrying automatically (delete {_failed_marker(kind).name} to retry).\n",
                  file=sys.stderr)


def record_calibration(directory, count):
    """Prompt for `count` sentences with the microphone and save them as WAVs in `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    print(f"\nRecording {count} sentences into {directory}. For each: press ENTER, read the "
          f"sentence naturally, press ENTER again.\nUse the real microphone at the real distance, "
          f"and vary your volume a little. Ctrl+C stops early.\n")
    saved = 0
    try:
        while saved < count:
            print(f"[{saved + 1}/{count}]  {CALIB_SENTENCES[saved % len(CALIB_SENTENCES)]}")
            audio = record_clip("  ENTER to start... ")
            if np.sqrt(np.mean(audio**2)) < MIN_RMS_WHISPER:
                print("  too quiet, again.\n")
                continue
            write_wav(directory / f"rec_{stamp}_{saved:03d}.wav", audio)
            saved += 1
            print()
    except KeyboardInterrupt:
        print(f"\nStopped after {saved} recordings.")


def load_calibration_chunks(directory, limit):
    """Fixed-size, normalised feature chunks from every WAV under `directory`."""
    files = sorted(Path(directory).rglob("*.wav"))
    chunks, used = [], 0
    for f in files:
        try:
            feats = compute_fbank(read_wav(f))
        except Exception as e:
            print(f"  skipping {f.name}: {e}")
            continue
        chunks.extend(make_chunks(feats, NPU_FRAMES))
        used += 1
        if len(chunks) >= limit:
            break
    print(f"{directory}: {len(chunks)} chunks from {used} files")
    return np.stack(chunks) if chunks else None


def fix_input_shape(src, dst, frames):
    """Make the model's input exactly [1, frames, 80] and re-infer all shapes."""
    import onnx
    from onnxruntime.tools.onnx_model_utils import make_dim_param_fixed

    model = onnx.load(str(src))
    graph = model.graph
    for dim, value in zip(graph.input[0].type.tensor_type.shape.dim[:2], (1, frames)):
        if dim.dim_param:
            make_dim_param_fixed(graph, dim.dim_param, value)
        else:
            dim.dim_value = value
    del graph.value_info[:]  # stale symbolic shapes: let inference redo them
    onnx.save(onnx.shape_inference.infer_shapes(model), str(dst))


class _CalibrationReader:
    """Calibration data feed for onnxruntime's static quantizer."""

    def __init__(self, input_name, chunks):
        self.input_name, self.chunks, self.i = input_name, chunks, 0

    def get_next(self):
        if self.i >= len(self.chunks):
            return None
        self.i += 1
        return {self.input_name: self.chunks[self.i - 1][np.newaxis]}

    def rewind(self):
        self.i = 0


def run_retrain(args):
    models = set(getattr(args, "models", None) or ["speaker"])
    if "all" in models:
        models = {"speaker", "stt", "tts", "vad"}
    others = models - {"speaker"}
    if others:
        from quantize import run_quantize
        if "stt" in others and getattr(args, "record", 0):
            record_calibration(Path(args.calib_dir), args.record)
            args.record = 0  # already done: the speaker step must not record again
        code = run_quantize(others, args)
        if "speaker" not in models:
            return code
    return _retrain_speaker(args)


def _retrain_speaker(args):
    """
    Quantize the speaker model to int8 for the NPU, calibrated on this microphone's speech.

    Needs `onnx` and onnxruntime's quantization tools. ST's onnxruntime may lack them, so if
    they're missing this re-runs itself inside venv-quant (made by setup.sh), which has a plain
    CPU onnxruntime used only for this. About 0.5 GB of RAM at peak: close other programs.
    """
    try:
        import onnx  # noqa: F401
        from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
        from onnxruntime.quantization.shape_inference import quant_pre_process
        import onnxruntime as ort
    except ImportError as e:
        helper = BASE_DIR / "venv-quant" / "bin" / "python"
        if helper.exists() and not os.environ.get("VOICE_ID_IN_QUANT_VENV"):
            print(f"Quantization tools not in this Python ({e}); continuing in venv-quant...\n")
            argv = ["tune", "--record", str(args.record), "--calib-dir", str(args.calib_dir),
                    "--max-calib", str(args.max_calib), "--method", args.method]
            if not args.per_channel:
                argv.append("--per-tensor")
            if args.eval_dir:
                argv += ["--eval-dir", str(args.eval_dir)]
            argv += ["--models", "speaker"]
            env = dict(os.environ, VOICE_ID_IN_QUANT_VENV="1")
            return subprocess.call([str(helper), str(BASE_DIR / "voice_id.py")] + argv, env=env)
        raise RuntimeError(
            f"Tuning needs 'onnx' and onnxruntime's quantization tools ({e}). Run setup.sh, "
            f"which installs them (in venv-quant on the board)."
        ) from e

    float_path = float_model_path()
    out = npu_model_path()
    calib_dir = Path(args.calib_dir)
    existing = sorted(calib_dir.rglob("*.wav")) if calib_dir.exists() else []
    count = args.record if args.record else (0 if existing else 30)
    if count:
        record_calibration(calib_dir, count)
    calib = load_calibration_chunks(calib_dir, args.max_calib)
    if calib is None:
        raise RuntimeError(f"No usable speech in {calib_dir}. Run `tune --record 30`.")
    if len(calib) < 50:
        print(f"WARNING: only {len(calib)} calibration chunks; 50+ is better. "
              f"Run `tune --record 30` again, ideally with other people.")

    fixed = out.with_name(out.stem + "_fixed.onnx")
    simple = out.with_name(out.stem + "_simple.onnx")
    fix_input_shape(float_path, fixed, NPU_FRAMES)
    quant_pre_process(str(fixed), str(simple), skip_symbolic_shape=False)
    session = ort.InferenceSession(str(simple), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    methods = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
               "entropy": CalibrationMethod.Entropy}
    print(f"Quantizing to int8 ({len(calib)} chunks, {args.method})... a few minutes.")
    quantize_static(
        str(simple), str(out), _CalibrationReader(input_name, calib),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=args.per_channel,
        calibrate_method=methods[args.method],
    )
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")

    # accuracy: do the quantized embeddings agree with the float ones?
    evalset = load_calibration_chunks(args.eval_dir, 200) if args.eval_dir else calib[:200]
    quant = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])

    def embed_all(sess):
        v = np.stack([sess.run(None, {input_name: c[np.newaxis]})[0][0] for c in evalset])
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)

    cos = np.sum(embed_all(session) * embed_all(quant), axis=1)
    print(f"\nQuantized vs float embedding cosine on {len(evalset)} chunks: "
          f"mean {cos.mean():.4f}, min {cos.min():.4f}, 5th percentile {np.percentile(cos, 5):.4f}")
    if cos.mean() < 0.95:
        print("Mean below 0.95: record more (and more varied) calibration speech with `tune --record 30`.")
    elif cos.mean() < 0.98:
        print("Usable; confirm with `test` before relying on it.")
    else:
        print("Close to the float model.")
    for tmp in (fixed, simple):
        tmp.unlink(missing_ok=True)
    print("\nNext: `python voice_id.py bench` (CPU vs NPU speed), then re-enroll people: "
          "NPU and CPU profiles are kept separate.")
    return 0
