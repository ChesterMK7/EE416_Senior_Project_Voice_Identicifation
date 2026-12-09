"""
Speech-to-text on the NPU: NeMo Citrinet-512 (CTC), int8, fixed input length.

Why this model and not Whisper: Whisper's decoder generates word by word with a growing cache,
which an NPU can't run. Citrinet is convolutions only and answers in ONE forward pass, so it can
be quantized to int8 with a fixed shape like the speaker model (quantize.quantize_stt does that)
and run on the NPU. Decoding the output (CTC greedy) is a few lines of numpy, done here.

Clips longer than CTC_FRAMES (5.12 s) are cut at the quietest moment near the end of each
window and the pieces' texts joined.

The int8 model makes small spelling slips ("fallls" for "fails"), so the final text goes through
a small autocorrect (see AUTOCORRECT below).
"""

import difflib
import os
import re
import time

import numpy as np

from config import CTC_FRAMES, CTC_ON_NPU, MODEL_DIR, NPU_PROVIDER, NPU_WARMUP_RUNS, ONNX_THREADS, SAMPLE_RATE
from fetch import fetch_archive
from nemo_features import HOP, features
from npu_info import create_session
from timing import log

_SHERPA_NEMO = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
ARCHIVES = {"citrinet-512": "sherpa-onnx-nemo-ctc-en-citrinet-512"}

# --- autocorrect for the int8 model's near-miss words ---
AUTOCORRECT = True  # set False to get the raw model output

# Words you expect to hear. A heard word that is close to one of these becomes it.
# Do NOT put the secret phrase's words here: it would push wrong speech toward the right words.
DOMAIN_WORDS = ["fails", "fail", "failed", "passes", "pass", "passed", "allowed"]  # edit this list

# Exact fixes, checked first. Add any recurring mistake you see: heard -> intended.
CORRECTIONS = {
    "fallls": "fails",
    "falls": "fails",
    "fales": "fails",
}

AUTOCORRECT_CUTOFF = 0.8  # 0..1, higher = only very close words get changed
AUTOCORRECT_MIN_LEN = 4   # shorter words are left alone


def autocorrect(text):
    """Fix near-miss words using CORRECTIONS first, then closeness to DOMAIN_WORDS."""

    def fix(match):
        word = match.group(0)
        low = word.lower()
        if low in CORRECTIONS:
            return CORRECTIONS[low]
        if low in DOMAIN_WORDS or len(low) < AUTOCORRECT_MIN_LEN:
            return word
        squeezed = re.sub(r"(.)\1{2,}", r"\1", low)  # "fallls" -> "fals": 3+ repeats cut to one
        for candidate in (low, squeezed):
            near = difflib.get_close_matches(candidate, DOMAIN_WORDS, n=1, cutoff=AUTOCORRECT_CUTOFF)
            if near:
                return near[0]
        return word

    return re.sub(r"[A-Za-z']+", fix, text)


def model_folder(name):
    return MODEL_DIR / "ctc" / name


def float_model_path(name):
    return model_folder(name) / "model.onnx"


def npu_model_path(name):
    """The fixed-shape int8 model made by `tune --models stt`."""
    return model_folder(name) / "model_npu.onnx"


def fetch_float_model(name):
    """Download the float model + tokens (needed to quantize it). Raises RuntimeError."""
    if name not in ARCHIVES:
        raise RuntimeError(f"Unknown CTC model '{name}' (choices: {', '.join(ARCHIVES)})")
    fetch_archive(f"{_SHERPA_NEMO}/{ARCHIVES[name]}.tar.bz2", model_folder(name),
                  keep=lambda n: n in ("model.onnx", "tokens.txt"))
    return float_model_path(name)


def split_clip(audio, window):
    """Cut `audio` into pieces of at most `window` samples, cutting where it is quietest."""
    pieces, start = [], 0
    while len(audio) - start > window:
        lo, hi = start + int(window * 0.75), start + window
        frames = np.abs(audio[lo:hi][: (hi - lo) // HOP * HOP]).reshape(-1, HOP).mean(axis=1)
        cut = lo + int(np.argmin(frames)) * HOP
        pieces.append(audio[start:cut])
        start = cut
    pieces.append(audio[start:])
    return pieces


class CtcSpeechToText:
    def __init__(self, session, tokens, npu):
        self.session, self.tokens, self.npu = session, tokens, npu
        self.input_name = session.get_inputs()[0].name
        self.blank = len(tokens) - 1  # NeMo puts <blk> last

    def _decode(self, logprobs):
        ids = logprobs.argmax(axis=-1)
        keep = [i for k, i in enumerate(ids) if i != self.blank and (k == 0 or i != ids[k - 1])]
        return "".join(self.tokens[i] for i in keep).replace("\u2581", " ").strip()

    def transcribe(self, audio):
        clip = np.asarray(audio, dtype=np.float32)
        texts = []
        for piece in split_clip(clip, CTC_FRAMES * HOP - 1):
            feats = features(piece, CTC_FRAMES)
            out = self.session.run(None, {self.input_name: feats[np.newaxis]})[0][0]
            texts.append(self._decode(out))
        text = " ".join(t for t in texts if t)
        if not any(c.isalnum() for c in text):  # silence can come out as a lone "."
            return ""
        return autocorrect(text) if AUTOCORRECT else text

    def close(self):
        self.session = None


def build(name):
    """Load the int8 CTC model (NPU if the provider is there, else CPU). Raises RuntimeError."""
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise RuntimeError(f"Needs 'onnxruntime' ({e})") from e
    path = npu_model_path(name)
    if not path.exists():
        raise RuntimeError(f"No int8 model at {path}. Make it with `python voice_id.py tune --models stt`.")
    tokens = [ln.rsplit(" ", 1)[0] for ln in
              (model_folder(name) / "tokens.txt").read_text(encoding="utf8").splitlines()]

    use_npu = NPU_PROVIDER in ort.get_available_providers() and CTC_ON_NPU and not os.environ.get("VOICE_ID_CTC_CPU")
    log(f"Loading speech-to-text model ({name}, int8, {'NPU' if use_npu else 'cpu'})...")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = ONNX_THREADS
    opts.log_severity_level = 3

    providers = [NPU_PROVIDER, "CPUExecutionProvider"] if use_npu else ["CPUExecutionProvider"]
    try:
        if use_npu:
            log("(the NPU provider compiles the model now; this can take a moment. Subsequent runs use npu_cache/)")
        started = time.perf_counter()
        session, coverage = create_session(ort, path, opts, providers)
        if use_npu:
            log(f"NPU compile/load took {time.perf_counter() - started:.0f} s")
    except Exception as e:
        raise RuntimeError(f"Could not load {path.name}: {e}") from e

    if use_npu and coverage:
        log(f"NPU coverage: {coverage}")
    if use_npu and session.get_providers()[0] != NPU_PROVIDER:
        log(f"WARNING: the NPU provider did not activate (active: {session.get_providers()}); using the CPU.")

    model = CtcSpeechToText(session, tokens, use_npu)
    for _ in range(NPU_WARMUP_RUNS if use_npu else 0):
        model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
    log("Speech model loaded.\n")
    return model
