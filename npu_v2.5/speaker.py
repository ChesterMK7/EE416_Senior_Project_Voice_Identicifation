"""
Speaker embeddings: the WeSpeaker ONNX model and turning a clip into a voice vector.

load_model(backend) -> SpeakerModel      (float on the CPU, or int8 on the NPU after `tune`)
get_embedding(model, audio) -> unit-norm vector

On an STM32MP2 with ST's onnxruntime (which has the VSINPU provider) and a quantized
<model>_npu.onnx next to the float one, the model runs on the NPU. Otherwise the float model
runs on the CPU. NPU and CPU embeddings differ slightly, so SpeakerModel.source says which one
made them and profiles are only compared with embeddings from the same source.
"""

import time
from pathlib import Path

import numpy as np

from audio import trim_silence
from config import (
    BACKEND_DEFAULT,
    EMBED_MODEL,
    EMBED_MODELS,
    MODEL_DIR,
    MODEL_SOURCE_PREFIX,
    NPU_PROVIDER,
    NPU_SLOW_MS,
    NPU_WARMUP_RUNS,
    NUM_MEL_BINS,
    ONNX_THREADS,
    TRIM_SILENCE,
)
from features import FEATURE_BACKEND, compute_fbank, make_chunks, normalise
from fetch import download
from npu_info import create_session
from timing import log


class SpeakerModel:
    """An onnxruntime session plus how to feed it. `frames` is the fixed input length, or None."""

    def __init__(self, session, frames, npu):
        self.session, self.frames, self.npu = session, frames, npu
        self.input_name = session.get_inputs()[0].name
        # Stored in every profile; profiles from a different source are never mixed.
        self.source = f"{MODEL_SOURCE_PREFIX}:{EMBED_MODEL}" + (":int8-npu" if npu else "")

    def run(self, chunk):
        """chunk: (frames, 80) float32 -> raw embedding vector."""
        out = self.session.run(None, {self.input_name: chunk[np.newaxis]})[0]
        return np.asarray(out, dtype=np.float32).reshape(-1)


def float_model_path():
    """Path to the float ONNX speaker model, downloading it on first use."""
    if EMBED_MODEL not in EMBED_MODELS:
        raise RuntimeError(f"Unknown EMBED_MODEL '{EMBED_MODEL}' (choices: {', '.join(EMBED_MODELS)})")
    filename, urls = EMBED_MODELS[EMBED_MODEL]
    path = MODEL_DIR / "wespeaker" / filename
    if not path.exists():
        download(urls, path, what="speaker model")
    return path


def npu_model_path():
    """Where the quantized fixed-shape model should be (made by `tune`)."""
    filename, _ = EMBED_MODELS[EMBED_MODEL]
    return MODEL_DIR / "wespeaker" / (Path(filename).stem + "_npu.onnx")


def load_model(backend=None):
    """
    Load the WeSpeaker ONNX speaker model. Raises RuntimeError on failure.

    Progress notes go to stderr, so stdout stays clean for results.
    """
    backend = backend or BACKEND_DEFAULT
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise RuntimeError(f"Needs 'onnxruntime' (on the board: ST's X-LINUX-AI build) ({e})") from e

    npu_available = NPU_PROVIDER in ort.get_available_providers()
    npu_file = npu_model_path()
    use_npu = False
    if backend == "npu":
        if not npu_available:
            raise RuntimeError(
                f"No {NPU_PROVIDER} in this onnxruntime (providers: {ort.get_available_providers()}). "
                f"Use ST's onnxruntime from X-LINUX-AI, in a venv made with --system-site-packages."
            )
        if not npu_file.exists():
            raise RuntimeError(
                f"No quantized model at {npu_file}. Make it with `python voice_id.py tune`."
            )
        use_npu = True
    elif backend == "auto":
        use_npu = npu_available and npu_file.exists()
        if npu_available and not use_npu:
            log(f"Note: NPU provider is available but {npu_file.name} is missing; using the CPU. "
                  f"Run `voice_id.py tune`.\n")

    path = npu_file if use_npu else float_model_path()
    label = "int8, NPU" if use_npu else "float, cpu"
    log(f"Loading speaker embedding model (WeSpeaker {EMBED_MODEL}, {label}; "
          f"features: {FEATURE_BACKEND})...")
    try:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = ONNX_THREADS
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3  # errors only
        providers = [NPU_PROVIDER, "CPUExecutionProvider"] if use_npu else ["CPUExecutionProvider"]
        session, coverage = create_session(ort, path, opts, providers)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load embedding model {path.name}. "
            f"Check the model cache in {MODEL_DIR}. Original error: {e}"
        ) from e

    active = session.get_providers()
    if use_npu and active[0] != NPU_PROVIDER:
        msg = f"the NPU provider did not activate (active: {active})"
        if backend == "npu":
            raise RuntimeError(msg)
        log(f"WARNING: {msg}; running on the CPU.")
    log(f"Active providers: {', '.join(active)}")
    if use_npu and coverage:
        log(f"NPU coverage: {coverage}")

    dim = session.get_inputs()[0].shape[1]
    model = SpeakerModel(session, dim if isinstance(dim, int) else None, use_npu)
    if model.frames:
        log(f"Fixed input: {model.frames} frames (~{model.frames / 100:.1f} s); "
              f"longer clips are split into overlapping chunks.")
    if use_npu:
        probe = np.zeros((model.frames, NUM_MEL_BINS), dtype=np.float32)
        for _ in range(NPU_WARMUP_RUNS):
            model.run(probe)
        started = time.perf_counter()
        model.run(probe)
        ms = (time.perf_counter() - started) * 1000
        log(f"NPU speed check: {ms:.0f} ms per {model.frames}-frame window")
        if ms > NPU_SLOW_MS:
            log(f"WARNING: that is slow for the NPU (over {NPU_SLOW_MS} ms), so many ops are probably "
                f"running on the CPU. Run `voice_id.py bench` to see which, and try "
                f"`voice_id.py tune --per-tensor`.")
    log("Model loaded.\n")
    return model


def get_embedding(model, audio):
    """Embed a 1-D float32 clip at SAMPLE_RATE; return a unit-norm vector."""
    if TRIM_SILENCE:
        audio = trim_silence(audio)
    try:
        feats = compute_fbank(audio)
    except ValueError as e:
        raise RuntimeError(str(e)) from e
    chunks = make_chunks(feats, model.frames) if model.frames else normalise(feats)[np.newaxis]
    try:
        vectors = []
        for chunk in chunks:
            v = model.run(chunk)
            vectors.append(v / (np.linalg.norm(v) + 1e-9))
    except Exception as e:
        raise RuntimeError(f"Embedding extraction failed: {e}") from e
    embedding = np.mean(vectors, axis=0)  # several chunks of one clip: average their directions
    return embedding / (np.linalg.norm(embedding) + 1e-9)
