# code split 60% claude / 40% Human
# idea split 90% human / 10% claude

"""
Voice identification, live from the microphone. Two modes:

    python voice_id.py train [--name NAME] [--speak] [--stt-model M]
    python voice_id.py test  [--phrase TEXT] [--no-transcript] [--stt-model M] [--speak]
    python voice_id.py download          (fetch all models ahead of time; used by setup.sh)
    python voice_id.py tune              (make the int8 NPU model, on the board)
    python voice_id.py bench             (time the speaker model on CPU and NPU)

train and test also take --backend auto|npu|cpu (default auto). On a board with the NPU but no
tuned model yet, they run `tune` first, automatically, once.

train = enroll a person (build / overwrite their voice profile)
test  = decide who is speaking and whether that is ALLOWED: a speaker the profiles
        can't identify is NOT ALLOWED, and so is a wrong phrase when --phrase is given

`python voice_id.py MODE --help` shows the options of one mode with examples.

Speaker embeddings come from a WeSpeaker VoxCeleb ResNet model in ONNX format, run with
onnxruntime (no torch, no CUDA). On an STM32MP2 it can run int8-quantized on the NPU through
the VSINPU provider, once `tune` has made the quantized model.
Without it the float model runs on the CPU. Make that model on the board with `tune`.
Features are Kaldi-style fbank, computed in this file.

test also transcribes what was said (Whisper) and prints it. With --phrase the person
must have said that text too. test --speak reads the phrase prompt aloud and announces
the verdict.

train --speak turns enrollment into a hands-free voice helper: it says each of the five
sentences aloud, listens (no key presses), checks the words loosely so accented speech
isn't rejected, and tells the person what to do next ("a bit quiet, please speak up").
It needs the microphone, speakers and the sherpa-onnx package; if either speech model
is missing it degrades (prints the prompts / asks for ENTER) instead of failing.

exit codes: 0 ok, 1 error, 2 bad arguments, 130 interrupted
"""

import argparse
import collections
import contextlib
import difflib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np
from mic_resample import Resampler, native_rate

try:
    import sounddevice as sd
except (ImportError, OSError) as e:  # OSError = PortAudio itself is missing
    sys.exit(f"This needs the 'sounddevice' package and PortAudio ({e}).")


# =============================================================================
# 1. WHAT THE SYSTEM SAYS  (change wording here; there are no sentences below this block)
# =============================================================================

# The sentences a person reads aloud to enroll: (sentence, volume).
# Five short sentences, chosen for the people who will actually be enrolled (office staff,
# many with accents, few who enjoy this) rather than for a phonetics lab:
#   * everyday words only (each occurs at least once per ~100,000 words of English), no tongue
#     twisters, names or digits: a reader doesn't stumble, and the speech-to-text check doesn't
#     misfire on rare words. "seashells" (about once per 3 million words) and "misty" were the
#     old problem children.
#   * together they contain all 39 English phonemes (the old three missed /ae/, /ch/, /zh/),
#     so the voice is sampled across the whole sound inventory, not a subset.
#   * 12-14 words, roughly 4-5 s each: long enough for a stable embedding, short enough to say
#     in one breath. Five takes (~20-25 s of speech): published enrollment studies show most
#     of the gain arriving by 3-5 utterances, and more takes mostly cost patience.
#   * mixed sentence shapes (statement, question, list) so intonation varies too.
# The model is text-independent, so the *words* don't matter to accuracy; they only guide what
# the person says. Take 3 is the "louder" one: its sentence is about a noisy room, so raising
# your voice feels natural, and it covers speaking over background noise.
ENROLL_TAKES = [
    ("I usually take the bus into town, but today I think I'll walk.", "normal"),
    ("Excuse me, could you tell me where the nearest post office is?", "normal"),
    ("The noise outside made it very hard to hear the voice on the phone.", "loud"),
    ("Yesterday I bought fresh bread, green beans, and a little bit of cheese.", "normal"),
    ("We should just have a quick meeting after this very long call.", "normal"),
]

# Extra instruction for a take that isn't at normal volume: (printed under the sentence,
# added to what the helper says). Volumes not listed here (i.e. "normal") get none.
VOLUME_HINTS = {
    "loud": (
        "speak this one louder than normal conversation",
        "Say this one a little louder, as if you're talking over background noise.",
    ),
    "whisper": (
        "speak this one as a whisper",
        "Say this one in a whisper.",
    ),
}

# Everything that is spoken aloud (and, for the enrollment helper, also printed).
# {curly} parts are filled in by the code.
SAY = {
    # --- test mode: the phrase prompt and the verdict ---
    "please_say": "Please say: {phrase}",
    "try_again": "Please try again.",
    "allowed": "Allowed. Welcome, {name}.",
    # Deliberately terse: the on-screen output says which check failed, but announcing that
    # to a room would tell an impostor whether it was their voice or their phrase that gave
    # them away.
    "not_allowed": "Not allowed.",
    # --- train --speak: the enrollment helper ---
    "welcome": (
        "Hello {name}. I'll help you set up your voice. "
        "I'll say a sentence and you repeat it in your normal voice. "
        "There are {total}, and it takes about two minutes."
    ),
    "sentence": "Sentence {number} of {total}.",
    "sentence_redo": "Let's redo sentence {number}.",
    "retry": "{advice} Let's try again. Please say: {phrase}",
    "one_more": "Good. Just one more.",
    "more_to_go": "Thank you. {remaining} more to go.",
    "redo_intro": "One of those sounded different from the rest, so let's redo it.",
    "finished": "All done. Thank you, your voice is saved.",
    "finished_flagged": (
        "All done, and your voice is saved. A couple of recordings sounded different "
        "from the rest, so if it has trouble recognizing you later, run this setup "
        "again somewhere quiet."
    ),
    "not_enough": "I couldn't get enough clear recordings. Please try again somewhere quieter.",
    "keep_last": "That's fine, I'll keep the last one.",
    "skip": "I couldn't get a clear recording of that one, so we'll move on.",
    # what the helper says when a take can't be used
    "heard_nothing": "I didn't hear anything.",
    "too_quiet": "That was a bit quiet. Please speak up a little.",
    "too_loud": "That was too loud and distorted. Please move back from the microphone a little.",
    "words_unclear": "I didn't quite catch the words.",
}

# Sentences read aloud by `tune --record` to calibrate the NPU model (about 8 s each).
CALIB_SENTENCES = [
    "The weather this morning was cloudy, but it cleared up by lunchtime.",
    "Could you please send me the report before the meeting on Thursday?",
    "I have been working here for about three years now.",
    "My favorite part of the day is the walk home along the river.",
    "We need to order more paper, pens, and coffee for the office.",
    "Please close the door quietly when you leave the room.",
    "The train was late again, so I missed the first part of the call.",
    "She asked whether anyone had seen the keys to the van.",
    "It took longer than expected, but everything works properly now.",
    "Let me know if you have any questions about the schedule.",
    "The new printer on the second floor is much faster than the old one.",
    "I think we should start the project again from the beginning.",
    "Thank you very much for your help with the delivery this week.",
    "He walked across the car park and waited by the main entrance.",
    "Do you want to have lunch together or work through the afternoon?",
    "The instructions were clear, so the setup only took a few minutes.",
    "Remember to save your work before you shut down the computer.",
    "Our customers usually call in the morning, around nine or ten.",
    "I would like a glass of water and a small piece of cake.",
    "They moved the meeting to a bigger room because more people came.",
    "Nobody expected the rain, so most of us got completely soaked.",
    "Please speak clearly and keep a steady distance from the microphone.",
    "After the storm passed, the streets were quiet and the air felt fresh.",
    "We finished the inspection early and drove back before dark.",
    "She reads a few pages every night before she goes to sleep.",
    "The manager explained the new rules to the whole team on Monday.",
    "A small group stayed behind to clean up after the event.",
    "I can hear a strange noise coming from the back of the machine.",
    "Between you and me, the second option seems a lot safer.",
    "Just a quick reminder that the office closes early on Friday.",
]


# Counts are spoken as words (voices read numerals less predictably)
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
                6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


# =============================================================================
# 2. SETTINGS  (paths, models and every tunable threshold)
# =============================================================================

# everything lives next to this script, so results don't depend on where you run it from
BASE_DIR = Path(__file__).resolve().parent
PROFILES_DIR = BASE_DIR / "voice_profiles"  # one <person>.json per person
MODEL_DIR = BASE_DIR / "pretrained_models"  # one cache folder for every model

SAMPLE_RATE = 16000  # everything (mic capture, model input) assumes this rate, mono

# --- speaker-embedding model: WeSpeaker, VoxCeleb-trained, ONNX, CPU ---
# All of these take 80-dim Kaldi fbank features and output a 256-dim embedding.
# "-lm" = large-margin fine-tuned (better accuracy). Bigger = slower and more accurate:
#   resnet34-lm   ~26 MB  fast, good default
#   resnet221-lm  ~90 MB
#   resnet293-lm  ~110 MB slowest, most accurate
#   campplus-lm   ~28 MB  CAM++, small and quick
# Each entry: (file name, [download URLs tried in order]).
# Changing EMBED_MODEL changes MODEL_SOURCE, so profiles made with another model are skipped
# (embeddings from different models are not comparable): re-train after switching.
_HF = "https://huggingface.co/Wespeaker"
_SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models"
EMBED_MODELS = {
    "resnet34-lm": (
        "wespeaker_en_voxceleb_resnet34_LM.onnx",
        [f"{_HF}/wespeaker-voxceleb-resnet34-LM/resolve/main/voxceleb_resnet34_LM.onnx",
         f"{_SHERPA}/wespeaker_en_voxceleb_resnet34_LM.onnx"],
    ),
    "resnet221-lm": (
        "wespeaker_en_voxceleb_resnet221_LM.onnx",
        [f"{_HF}/wespeaker-voxceleb-resnet221-LM/resolve/main/voxceleb_resnet221_LM.onnx",
         f"{_SHERPA}/wespeaker_en_voxceleb_resnet221_LM.onnx"],
    ),
    "resnet293-lm": (
        "wespeaker_en_voxceleb_resnet293_LM.onnx",
        [f"{_HF}/wespeaker-voxceleb-resnet293-LM/resolve/main/voxceleb_resnet293_LM.onnx",
         f"{_SHERPA}/wespeaker_en_voxceleb_resnet293_LM.onnx"],
    ),
    "campplus-lm": (
        "wespeaker_en_voxceleb_CAM++_LM.onnx",
        [f"{_SHERPA}/wespeaker_en_voxceleb_CAM++_LM.onnx"],
    ),
}
EMBED_MODEL = "resnet34-lm"
NPU_PROVIDER = "VSINPUExecutionProvider"  # onnxruntime's name for the STM32MP2 NPU backend
# "auto" = NPU when the provider is installed AND <model>_npu.onnx exists, else CPU.
# "npu"  = NPU or fail with an explanation.  "cpu" = float model on the CPU, always.
BACKEND_CHOICES = ("auto", "npu", "cpu")
BACKEND_DEFAULT = "auto"
NPU_WARMUP_RUNS = 2  # first NPU runs are slow (graph set-up); do them before real audio
BENCH_RUNS = 20
# Stored in every profile. load_model() adds ":int8-npu" for the quantized model, because its
# embeddings are not identical to the float model's, so profiles are not shared between them.
MODEL_SOURCE = f"wespeaker-onnx:voxceleb:{EMBED_MODEL}"
ONNX_THREADS = 0  # 0 = let onnxruntime choose; set e.g. 2 to cap CPU use

# --- speech models: all ONNX, run through sherpa-onnx on the CPU ---
# STT = Whisper (int8), TTS = Piper voice, plus a small Silero VAD that decides when you
# have started and stopped talking (Whisper itself only transcribes finished clips).
# tiny.en is the lightest; base.en is more accurate; small.en more again (slower, bigger).
STT_MODEL = "tiny.en"
STT_MODEL_CHOICES = ("tiny.en", "base.en", "small.en")
TTS_MODEL = "vits-piper-en_US-amy-low"  # any vits-piper-* from the sherpa-onnx tts-models releases
TTS_SPEAKER_ID = 0
TTS_SPEED = 1.0
SPEECH_THREADS = 2  # CPU threads for Whisper / Piper (the board has two A35 cores)
WHISPER_MAX_SECONDS = 30  # Whisper reads at most 30 s of audio
_SHERPA_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
VAD_URL = f"{_SHERPA_RELEASES}/asr-models/silero_vad.onnx"
VAD_THRESHOLD = 0.5
VAD_SPEECH_LEAD = 0.6  # seconds kept before the first detected speech (detection lags a little)
VAD_SPEECH_TAIL = 0.4  # seconds kept after the last

# --- audio quality gates ---
MIN_DURATION = 1.0  # seconds; shorter clips are re-recorded
MIN_RMS_NORMAL = 0.01  # quieter than this is rejected for normal/loud takes
MIN_RMS_WHISPER = 0.003  # same for whispered takes; also the permissive floor for test clips
MAX_CLIPPED_FRACTION = 0.001  # more clipped samples than this = noisy, peaking, crackling audio
CLIP_LEVEL = 0.99  # amplitude above which a sample counts as "clipped"
MIN_ACCEPTABLE_SNR_DB = 8.0  # test clips noisier than this get rejected before scoring

# --- enrollment ---
# NOTE: the similarity thresholds below were tuned for a different model (ReDimNet) and then
# shifted for WeSpeaker, whose cosine scores run lower. Treat them as a starting point and
# check the scores printed by `test` for your own people and microphone.
MIN_ENROLL_EXEMPLARS = 3  # need at least this many usable takes to build a profile
OUTLIER_SIMILARITY_THRESHOLD = 0.35  # a take averaging below this vs. its siblings is flagged for re-record
MAX_EXEMPLARS = 30  # oldest exemplars dropped past this, per person (keeps memory and storage in check)

# --- trimming silence before embedding ---
# Leading/trailing silence drags a voice embedding toward "silence" and lowers the score (a
# padded clip scored far below the same words trimmed), so clips are trimmed to the speech first.
TRIM_SILENCE = True
TRIM_FRAME_SECONDS = 0.02
TRIM_LEVEL = 0.1  # a frame counts as speech above this fraction of the loud-speech level (-20 dB)
TRIM_MARGIN_SECONDS = 0.15  # kept either side of the speech
TRIM_MIN_SECONDS = 1.0  # never trim a clip below this

# --- deciding who is speaking ---
CENTROID_WEIGHT = 0.4  # how much the "average voice" counts
MAX_EXEMPLAR_WEIGHT = 0.6  # vs. the single closest individual recording
TEMPERATURE = 0.10  # softmax sharpness for the reported confidence %; lower = more peaked
FALLBACK_THRESHOLD = 0.50  # used when self-calibration has no impostor data (one enrolled speaker)
PHRASE_MATCH_THRESHOLD = 0.75  # word-level similarity (0..1) needed to accept --phrase

# --- rolling enrollment (test mode folds strong matches back into the profile) ---
MIN_COMBINED_SCORE_TO_LEARN = 0.60  # only learn from clearly successful matches
UPDATE_SIMILARITY_THRESHOLD = 0.50  # second, independent gate vs. the current centroid

# --- guided enrollment (train --speak) ---
# Enrollment is text-independent, so the spoken words are only a check that the person said
# something like the sentence (and that nobody else was talking). Accented speech and a small
# speech model make word errors normal, so this is far more forgiving than the 0.75 used to
# verify a passphrase in test mode. Below it, the person is asked to try again.
ENROLL_PHRASE_THRESHOLD = 0.5  # word-level similarity needed to accept a take
GUIDE_MAX_ATTEMPTS = 3  # tries per sentence; then keep a clean-but-mismatched take or skip it
GUIDE_LISTEN_SECONDS = 15.0  # hard cap on one take
GUIDE_FIRST_SPEECH_SECONDS = 10.0  # give up if nothing is said this long after the prompt
GUIDE_END_SILENCE_SECONDS = 2.0  # this much quiet after speech ends the take
GUIDE_LISTEN_DELAY = 0.3  # let the speaker's echo die before the microphone opens
MIC_BLOCK_SECONDS = 0.1  # size of each block handed to the speech model while listening

# Speech models, loaded by run_train / run_test when wanted. None = not available.
stt = None  # Whisper speech-to-text (SpeechToText)
tts = None  # Piper text-to-speech (TextToSpeech)


# =============================================================================
# 3b. FEATURES  (WeSpeaker takes 80-dim Kaldi fbank, not raw audio)
# =============================================================================

NUM_MEL_BINS = 80
FRAME_LENGTH_MS = 25.0
FRAME_SHIFT_MS = 10.0
# The NPU model has a fixed input length (NPUs want static shapes): 300 frames = about 3 s.
# `tune` bakes this into the model; load_model() reads it back from the model's input shape.
NPU_FRAMES = 300
CHUNK_HOP_FRACTION = 0.5  # long clips: chunks overlap by this much (0.5 = half a chunk)
MAX_CHUNKS = 6  # long clips: at most this many chunks are embedded (spread evenly)
MIN_FRAMES = 20  # 10 ms each; fewer than this is too short to embed

try:  # optional: the numpy code below gives the same features if this isn't installed
    import kaldi_native_fbank as _knf
except ImportError:
    _knf = None

FEATURE_BACKEND = "kaldi-native-fbank" if _knf is not None else "numpy"


# --- numpy implementation of torchaudio.compliance.kaldi.fbank (WeSpeaker's recipe) ---

_mel_cache = {}


def _mel_banks(n_fft, num_bins, sample_rate, low_freq=20.0, high_freq=None):
    key = (n_fft, num_bins, sample_rate)
    if key in _mel_cache:
        return _mel_cache[key]
    high_freq = sample_rate / 2.0 if high_freq is None else high_freq

    def mel(f):
        return 1127.0 * np.log(1.0 + f / 700.0)

    n_bins = n_fft // 2  # Kaldi leaves the Nyquist bin out
    bin_width = sample_rate / n_fft
    mel_low, mel_high = mel(low_freq), mel(high_freq)
    delta = (mel_high - mel_low) / (num_bins + 1)
    mels = mel(bin_width * np.arange(n_bins))
    banks = np.zeros((num_bins, n_bins), dtype=np.float32)
    for i in range(num_bins):
        left = mel_low + i * delta
        center = left + delta
        right = left + 2 * delta
        up = (mels - left) / (center - left)
        down = (right - mels) / (right - center)
        banks[i] = np.maximum(0.0, np.minimum(up, down))
    _mel_cache[key] = banks
    return banks


def _fbank_numpy(samples):
    """samples: float32 array scaled to int16 range. Returns (frames, 80) log-mel features."""
    frame_len = int(SAMPLE_RATE * FRAME_LENGTH_MS / 1000)  # 400
    shift = int(SAMPLE_RATE * FRAME_SHIFT_MS / 1000)  # 160
    n = len(samples)
    if n < frame_len:
        return np.zeros((0, NUM_MEL_BINS), dtype=np.float32)
    n_frames = 1 + (n - frame_len) // shift
    idx = np.arange(frame_len)[None, :] + shift * np.arange(n_frames)[:, None]
    frames = samples[idx].astype(np.float64)
    frames -= frames.mean(axis=1, keepdims=True)  # remove DC offset
    prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = frames - 0.97 * prev  # pre-emphasis
    window = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(frame_len) / (frame_len - 1))
    frames *= window
    n_fft = 512
    power = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2
    banks = _mel_banks(n_fft, NUM_MEL_BINS, SAMPLE_RATE)
    mel_energy = power[:, : n_fft // 2] @ banks.T
    return np.log(np.maximum(mel_energy, np.finfo(np.float32).eps)).astype(np.float32)


def _fbank_knf(samples):
    opts = _knf.FbankOptions()
    opts.frame_opts.samp_freq = SAMPLE_RATE
    opts.frame_opts.frame_length_ms = FRAME_LENGTH_MS
    opts.frame_opts.frame_shift_ms = FRAME_SHIFT_MS
    opts.frame_opts.dither = 0.0
    opts.frame_opts.window_type = "hamming"
    opts.frame_opts.snip_edges = True
    opts.mel_opts.num_bins = NUM_MEL_BINS
    opts.energy_floor = 0.0
    opts.use_energy = False
    fbank = _knf.OnlineFbank(opts)
    fbank.accept_waveform(SAMPLE_RATE, samples.tolist())
    fbank.input_finished()
    n = fbank.num_frames_ready
    if n == 0:
        return np.zeros((0, NUM_MEL_BINS), dtype=np.float32)
    return np.stack([fbank.get_frame(i) for i in range(n)]).astype(np.float32)


def compute_fbank(audio, use_numpy=False):
    """
    Raw 80-dim Kaldi fbank (no mean normalisation yet) of mono 16 kHz float audio in [-1, 1].

    Samples are scaled to int16 range first, as WeSpeaker does. Returns (frames, 80).
    Raises ValueError if the audio is too short.
    """
    samples = np.asarray(audio, dtype=np.float32) * 32768.0
    feats = _fbank_numpy(samples) if (use_numpy or _knf is None) else _fbank_knf(samples)
    if len(feats) < MIN_FRAMES:
        raise ValueError(f"Audio too short to analyse ({len(feats)} feature frames)")
    return feats


def normalise(feats):
    """Cepstral mean normalisation over time (what WeSpeaker applies before the network)."""
    return feats - feats.mean(axis=0, keepdims=True)


def make_chunks(feats, length):
    """
    Cut (frames, 80) features into (n, length, 80) fixed-size, mean-normalised chunks.

    * shorter than `length`: the clip is repeated to fill one chunk
    * longer: overlapping chunks (MAX_CHUNKS at most, spread evenly, last one flush with the end)
    """
    n = len(feats)
    if n <= length:
        chunks = [feats[np.arange(length) % n]]
    else:
        hop = max(1, int(length * CHUNK_HOP_FRACTION))
        starts = list(range(0, n - length + 1, hop))
        if starts[-1] + length < n:
            starts.append(n - length)
        if len(starts) > MAX_CHUNKS:
            starts = [starts[i] for i in np.linspace(0, len(starts) - 1, MAX_CHUNKS).round().astype(int)]
        chunks = [feats[s : s + length] for s in starts]
    return np.stack([normalise(c) for c in chunks]).astype(np.float32)


# =============================================================================
# 3. HELPERS  (everything here is used in more than one place)
# =============================================================================


def number_word(n):
    return NUMBER_WORDS.get(n, str(n))


def record_clip(prompt="press ENTER to start recording"):
    """
    Capture one microphone take (ENTER to start, ENTER to stop).

    Retries on failure to open the input stream, empty capture, or capture shorter than
    MIN_DURATION, so the caller always ends up with a usable array.

    Returns:
        float32 numpy array
    """
    while True:
        input(prompt)
        frames = []

        def callback(indata, frame_count, time_info, status):
            if status:
                print(f"  [mic status: {status}]")
            frames.append(rs(indata[:, 0]).reshape(-1, 1))

        try:
            native = native_rate(); rs = Resampler(native); stream = sd.InputStream(
                samplerate=native, channels=1, dtype="float32", callback=callback
            )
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

        audio = np.concatenate(frames, axis=0).flatten()
        duration = len(audio) / SAMPLE_RATE
        if duration < MIN_DURATION:
            print(f"  Only {duration:.2f}s captured, that's too short — try again.\n")
            continue

        return audio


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


def phrase_similarity(expected, heard):
    """Word-level similarity in [0, 1] between the expected and the heard text."""

    def words(text):  # lowercase, punctuation dropped
        return re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("\u2019", "'")).split()

    expected_words, heard_words = words(expected), words(heard)
    if not expected_words or not heard_words:
        return 0.0
    return difflib.SequenceMatcher(None, expected_words, heard_words, autojunk=False).ratio()


def say(text):
    """Speak `text` if there is a voice. A speaker problem only warns, then goes silent."""
    global tts
    if tts is None:
        return
    try:
        tts.say(text, speed=None)
        tts.wait()
    except KeyboardInterrupt:
        tts.stop()
        raise
    except Exception as e:
        print(f"(could not speak, continuing silently: {e})", file=sys.stderr)
        with contextlib.suppress(Exception):
            tts.close()
        tts = None


def guide_say(text):
    """The enrollment helper's voice: always printed, and spoken too if there is a speaker."""
    print(f"  Guide: {text}")
    say(text)


# --- speaker-embedding model (WeSpeaker ONNX) ---


def _download(urls, dest, min_bytes=1_000_000):
    """Download the first URL that works to `dest` (via a temp file). Raises RuntimeError."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            print(f"Downloading {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "voice_id/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
                shutil.copyfileobj(resp, f)
            if tmp.stat().st_size < min_bytes:  # an error page, not a model
                raise RuntimeError(f"file too small ({tmp.stat().st_size} bytes)")
            os.replace(tmp, dest)
            return
        except Exception as e:
            errors.append(f"  {url}: {e}")
            with contextlib.suppress(OSError):
                tmp.unlink()
    raise RuntimeError("Could not download the speaker model:\n" + "\n".join(errors))


class SpeakerModel:
    """An onnxruntime session plus how to feed it. `frames` is the fixed input length, or None."""

    def __init__(self, session, frames, npu):
        self.session, self.frames, self.npu = session, frames, npu
        self.input_name = session.get_inputs()[0].name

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
        _download(urls, path)
    return path


def npu_model_path():
    """Where the quantized fixed-shape model should be (made by `tune`)."""
    filename, _ = EMBED_MODELS[EMBED_MODEL]
    return MODEL_DIR / "wespeaker" / (Path(filename).stem + "_npu.onnx")


def load_model(backend=None):
    """
    Load the WeSpeaker ONNX speaker model. Raises RuntimeError on failure.

    On an STM32MP2 with ST's onnxruntime (which has the VSINPU provider) and a quantized
    <model>_npu.onnx next to the float one, this runs on the NPU. Otherwise it runs the
    float model on the CPU.
    """
    global MODEL_SOURCE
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
            print(f"Note: NPU provider is available but {npu_file.name} is missing; using the CPU. "
                  f"Run `voice_id.py tune`.\n")

    path = npu_file if use_npu else float_model_path()
    label = "int8, NPU" if use_npu else "float, cpu"
    print(f"Loading speaker embedding model (WeSpeaker {EMBED_MODEL}, {label}; "
          f"features: {FEATURE_BACKEND})...")
    try:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = ONNX_THREADS
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3  # errors only
        providers = [NPU_PROVIDER, "CPUExecutionProvider"] if use_npu else ["CPUExecutionProvider"]
        session = ort.InferenceSession(str(path), opts, providers=providers)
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
        print(f"WARNING: {msg}; running on the CPU.", file=sys.stderr)
    print(f"Active providers: {', '.join(active)}")

    dim = session.get_inputs()[0].shape[1]
    model = SpeakerModel(session, dim if isinstance(dim, int) else None, use_npu)
    if model.frames:
        print(f"Fixed input: {model.frames} frames (~{model.frames / 100:.1f} s); "
              f"longer clips are split into overlapping chunks.")
    if use_npu:
        for _ in range(NPU_WARMUP_RUNS):
            model.run(np.zeros((model.frames, NUM_MEL_BINS), dtype=np.float32))
    MODEL_SOURCE = f"wespeaker-onnx:voxceleb:{EMBED_MODEL}" + (":int8-npu" if use_npu else "")
    print("Model loaded.\n")
    return model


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


# --- speech models (Whisper STT, Piper TTS, Silero VAD; all ONNX via sherpa-onnx) ---


def _sherpa():
    try:
        import sherpa_onnx
    except (ImportError, OSError) as e:
        raise RuntimeError(
            f"Speech needs the 'sherpa-onnx' package: pip install sherpa-onnx ({e})"
        ) from e
    return sherpa_onnx


def _fetch_archive(url, folder, keep):
    """
    Download a .tar.bz2 of model files into `folder` once, keeping only what `keep(name)` accepts
    (the archives also hold float copies and test audio that would waste a small board's disk).
    """
    import tarfile

    if folder.exists() and any(folder.iterdir()):
        return
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "download.tar.bz2"
    _download([url], archive)
    try:
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                parts = Path(member.name).parts[1:]  # drop the archive's top folder
                if member.isfile() and parts and keep("/".join(parts)):
                    target = (folder.joinpath(*parts)).resolve()
                    if folder.resolve() not in target.parents:  # no path tricks
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
    finally:
        archive.unlink(missing_ok=True)


class SpeechToText:
    """Whisper through sherpa-onnx, plus a VAD factory for hands-free listening."""

    def __init__(self, recognizer, vad_path):
        self.recognizer, self.vad_path = recognizer, vad_path

    def transcribe(self, audio):
        """Text of a mono 16 kHz float clip (first WHISPER_MAX_SECONDS of it)."""
        clip = np.asarray(audio, dtype=np.float32)[: WHISPER_MAX_SECONDS * SAMPLE_RATE]
        stream = self.recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, clip)
        self.recognizer.decode_stream(stream)
        return stream.result.text.strip()

    def new_vad(self):
        """A fresh voice-activity detector (call .accept_waveform(block), .is_speech_detected())."""
        sherpa_onnx = _sherpa()
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(self.vad_path)
        cfg.silero_vad.threshold = VAD_THRESHOLD
        cfg.silero_vad.min_silence_duration = 0.25
        cfg.silero_vad.min_speech_duration = 0.25
        cfg.silero_vad.window_size = 512
        cfg.sample_rate = SAMPLE_RATE
        cfg.num_threads = 1
        return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=GUIDE_LISTEN_SECONDS + 5)

    def close(self):
        self.recognizer = None


class TextToSpeech:
    """Piper through sherpa-onnx; plays through the default sound output."""

    def __init__(self, engine):
        self.engine = engine

    def say(self, text, speed=None):
        generated = self.engine.generate(text, sid=TTS_SPEAKER_ID, speed=speed or TTS_SPEED)
        samples = np.asarray(generated.samples, dtype=np.float32)
        rate = generated.sample_rate
        try:
            sd.play(samples, rate)
        except Exception:  # some sound cards refuse the voice's native rate: resample and retry
            target = int(sd.query_devices(kind="output")["default_samplerate"])
            samples = np.interp(
                np.linspace(0, len(samples) - 1, int(len(samples) * target / rate)),
                np.arange(len(samples)), samples,
            ).astype(np.float32)
            sd.play(samples, target)

    def wait(self):
        sd.wait()

    def stop(self):
        sd.stop()

    def close(self):
        self.engine = None


def load_stt(model_name):
    """Load Whisper speech-to-text and the VAD (downloads on first use). Raises RuntimeError."""
    sherpa_onnx = _sherpa()
    print(f"Loading speech-to-text model (whisper {model_name}, int8)...")
    folder = MODEL_DIR / "whisper" / model_name
    try:
        _fetch_archive(
            f"{_SHERPA_RELEASES}/asr-models/sherpa-onnx-whisper-{model_name}.tar.bz2",
            folder,
            keep=lambda n: n.endswith(".int8.onnx") or n.endswith("tokens.txt"),
        )
        vad_path = MODEL_DIR / "whisper" / "silero_vad.onnx"
        if not vad_path.exists():
            _download([VAD_URL], vad_path, min_bytes=100_000)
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
    print("Speech model loaded.\n")
    return SpeechToText(recognizer, vad_path)


def load_tts():
    """Load the Piper text-to-speech voice (downloads on first use). Raises RuntimeError."""
    sherpa_onnx = _sherpa()
    print(f"Loading text-to-speech voice ({TTS_MODEL})...")
    folder = MODEL_DIR / "piper" / TTS_MODEL
    try:
        _fetch_archive(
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
    except Exception as e:
        raise RuntimeError(f"Could not load voice '{TTS_MODEL}': {e}") from e
    print("Voice loaded.\n")
    return TextToSpeech(engine)


# --- embedding maths ---


def cosine_similarity(a, b):
    """Cosine similarity between two vectors, in [-1, 1]."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def exemplar_vectors(profile):
    """Stack a profile's stored exemplar vectors into an (n, d) array."""
    return np.array([e["vector"] for e in profile["exemplars"]])


def combined_score(centroid_sim, max_exemplar_sim):
    """Weighted blend of centroid similarity and best single-exemplar similarity."""
    return CENTROID_WEIGHT * centroid_sim + MAX_EXEMPLAR_WEIGHT * max_exemplar_sim


def find_outlier_takes(exemplars):
    """Indices of exemplars whose average similarity to all the others is below the threshold."""
    vectors = np.array([e["vector"] for e in exemplars])
    outliers = []
    for i in range(len(vectors)):
        others = [
            cosine_similarity(vectors[i], vectors[j]) for j in range(len(vectors)) if j != i
        ]
        if others and np.mean(others) < OUTLIER_SIMILARITY_THRESHOLD:
            outliers.append(i)
    return outliers


# --- profile storage: one <person>.json per person ---


def profile_path(person):
    return PROFILES_DIR / f"{person}.json"


def load_profile(person):
    """Return the person's profile dict, or None if they aren't enrolled."""
    path = profile_path(person)
    if not path.exists():
        return None
    with open(path, "r") as f:
        return json.load(f)


def save_profile(person, profile):
    """Write a profile dict to disk (via a temp file, so a crash can't leave half a profile)."""
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=PROFILES_DIR, prefix=".voice_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(profile, f, indent=2)
        shutil.move(tmp_path, profile_path(person))
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def build_profile(person, exemplars, outlier_indices):
    """
    Assemble the on-disk profile dict from a list of exemplar dicts (each has a "vector").

    `outlier_indices` are the indices into `exemplars` that were flagged as inconsistent.
    """
    embeddings = np.stack([np.array(e["vector"], dtype=np.float32) for e in exemplars])
    centroid = embeddings.mean(axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
    pairwise = [
        cosine_similarity(embeddings[i], embeddings[j])
        for i in range(len(embeddings))
        for j in range(i + 1, len(embeddings))
    ] or [1.0]
    return {
        "person": person,
        "model_source": MODEL_SOURCE,
        "centroid": centroid.tolist(),
        "n_samples": len(exemplars),
        "enrollment_similarity": {
            "mean_pairwise": float(np.mean(pairwise)),
            "min_pairwise": float(np.min(pairwise)),
            "max_pairwise": float(np.max(pairwise)),
            "flagged_takes": outlier_indices,
        },
        "exemplars": exemplars,
    }


# --- guided enrollment: capturing one take with the voice helper ---


def listen(phrase):
    """
    Hands-free capture of one take: returns (audio, heard). audio is None if nothing was said.

    A voice-activity detector watches the microphone. The window closes when speech began and
    GUIDE_END_SILENCE_SECONDS of quiet followed, or nothing was said for
    GUIDE_FIRST_SPEECH_SECONDS, or GUIDE_LISTEN_SECONDS passed. Time is counted in captured
    audio, not wall-clock. A pause mid-sentence is fine (it must outlast the end silence).
    Whisper then transcribes the speech that was captured.
    """
    time.sleep(GUIDE_LISTEN_DELAY)  # the helper has just spoken: let the echo die down

    mic_blocks = queue.Queue()
    blocks = []
    now = 0.0  # seconds of audio captured so far
    first_speech = last_speech = None

    def on_mic(indata, frame_count, time_info, status):
        if status:
            print(f"  [mic status: {status}]")
        out = rs(indata[:, 0])
        if len(out): mic_blocks.put(out)
    native = native_rate()
    rs = Resampler(native)
    try:
        mic = sd.InputStream(
            samplerate=native,
            channels=1,
            dtype="float32",
            blocksize=int(MIC_BLOCK_SECONDS * native),
            callback=on_mic,
        )
    except Exception as e:
        raise RuntimeError(f"Could not open microphone: {e}") from e

    vad = stt.new_vad()
    with mic:
        while True:
            try:
                block = mic_blocks.get(timeout=0.25)  # timeout keeps Ctrl+C responsive
            except queue.Empty:
                continue
            blocks.append(block)
            now += len(block) / SAMPLE_RATE
            vad.accept_waveform(block)
            if vad.is_speech_detected():
                if first_speech is None:
                    first_speech = now
                last_speech = now

            if first_speech is None:
                give_up = now >= GUIDE_FIRST_SPEECH_SECONDS
            else:
                give_up = now - last_speech >= GUIDE_END_SILENCE_SECONDS
            if give_up or now >= GUIDE_LISTEN_SECONDS:
                break

    if first_speech is None:
        return None, ""
    audio = np.concatenate(blocks)
    start = max(0, int((first_speech - VAD_SPEECH_LEAD) * SAMPLE_RATE))
    end = min(len(audio), int((last_speech + VAD_SPEECH_TAIL) * SAMPLE_RATE))
    audio = audio[start:end]
    return audio, stt.transcribe(audio)


def capture_take(number, total, phrase, volume, redo=False):
    """
    Get one usable take with the voice helper, coaching the person between attempts.

    A recording that is too quiet, clipped or empty is never accepted. One that is clean
    but whose words don't match (accents, a small speech model) is kept as a last resort
    after GUIDE_MAX_ATTEMPTS: the model is text-independent, so the audio is still good.

    Returns:
        The audio, or None when no usable recording was made and the sentence is skipped.
    """
    min_rms = MIN_RMS_WHISPER if volume == "whisper" else MIN_RMS_NORMAL
    fallback = None  # clean audio whose words didn't match
    advice = ""

    for attempt in range(1, GUIDE_MAX_ATTEMPTS + 1):
        if attempt == 1:
            intro = [
                SAY["sentence_redo"].format(number=number_word(number))
                if redo
                else SAY["sentence"].format(number=number_word(number), total=number_word(total))
            ]
            if volume in VOLUME_HINTS:
                intro.append(VOLUME_HINTS[volume][1])
            intro.append(SAY["please_say"].format(phrase=phrase))
            guide_say(" ".join(intro))
        else:
            guide_say(SAY["retry"].format(advice=advice, phrase=phrase))

        if stt is None:  # no hands-free listening: ENTER to start and stop, no word check
            audio = record_clip("  Press ENTER, say the sentence, then press ENTER again to stop...")
            heard = None
        else:
            audio, heard = listen(phrase)

        if audio is None or len(audio) / SAMPLE_RATE < MIN_DURATION:
            advice = SAY["heard_nothing"]
            continue
        issues = " ".join(check_audio_quality(audio, min_rms))
        if "too quiet" in issues:
            advice = SAY["too_quiet"]
            continue
        if "clipping" in issues:
            advice = SAY["too_loud"]
            continue

        if heard is not None:
            score = phrase_similarity(phrase, heard)
            print(f"  Heard: {heard!r} (match {score:.2f}, needs >= {ENROLL_PHRASE_THRESHOLD:.2f})")
            if score < ENROLL_PHRASE_THRESHOLD:
                fallback = audio
                advice = SAY["words_unclear"]
                continue
        return audio

    if fallback is not None:
        guide_say(SAY["keep_last"])
        return fallback
    guide_say(SAY["skip"])
    return None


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
        code = run_tune(tune_args)
    except (RuntimeError, ValueError, OSError) as e:
        print(f"Tuning failed: {e}", file=sys.stderr)
        code = 1
    if code != 0 or not npu_model_path().exists():
        if backend == "npu":
            raise RuntimeError("Tuning did not produce an NPU model; see the messages above.")
        print("WARNING: tuning did not finish; using the CPU model for now.\n", file=sys.stderr)


# =============================================================================
# 4. TRAIN: enroll a person
# =============================================================================


def run_train(args):
    global stt, tts

    ensure_npu_model(args.backend)

    # The voice helper (--speak). Its two halves are optional: a missing one only warns and
    # the helper carries on with what it has.
    guided = False
    if args.speak:
        try:
            stt = load_stt(args.stt_model)  # pay the (slow) load up front, not mid-enrollment
        except RuntimeError as e:
            print(
                f"WARNING: {e}\nNo hands-free listening: press ENTER to start and stop each take.\n",
                file=sys.stderr,
            )
        try:
            tts = load_tts()
        except RuntimeError as e:
            print(f"WARNING: {e}\nNo spoken prompts: they will only be printed.\n", file=sys.stderr)
        guided = stt is not None or tts is not None
        if not guided:
            print("--speak ignored: neither speech model is available.\n", file=sys.stderr)

    model = load_model(args.backend)

    # --- who is being enrolled ---
    name = args.name
    if name is None:
        name = input("Name to enroll: ").strip()
        if not name:
            print("Name can't be empty.")
            return 0
    person = re.sub(r"[^A-Za-z0-9_-]", "_", name.strip()).strip("_")  # safe for a filename
    if not person:
        raise ValueError("Name must contain at least one letter, digit, '-' or '_'.")
    if profile_path(person).exists():
        confirm = input(f"'{person}' is already enrolled. Overwrite their profile? [y/N]: ")
        if confirm.strip().lower() != "y":
            print("Cancelled.")
            return 0

    # --- record one take per sentence ---
    total = len(ENROLL_TAKES)
    print(f"\nEnrolling '{person}'. {total} short sentences to say.\n")
    if guided:
        guide_say(SAY["welcome"].format(name=person.replace("_", " "), total=number_word(total)))

    exemplars = []
    specs = []  # (take number, sentence, volume) for each exemplar, same order
    for take_num, (phrase, volume) in enumerate(ENROLL_TAKES, start=1):
        print(f"Recording {take_num}/{total} (volume: {volume}):")
        print(f'  "{phrase}"')
        if volume in VOLUME_HINTS:
            print(f"  ({VOLUME_HINTS[volume][0]})")

        if guided:
            audio = capture_take(take_num, total, phrase, volume)
            if audio is None:
                continue  # couldn't get this one; the profile can do without it
            print(f"  Captured ({len(audio) / SAMPLE_RATE:.2f}s)\n")
        else:
            audio = record_take(volume)

        exemplars.append(
            {"vector": get_embedding(model, audio).tolist(), "volume": volume, "source": "enroll"}
        )
        specs.append((take_num, phrase, volume))

        if guided:
            remaining = total - take_num
            if remaining == 1:
                guide_say(SAY["one_more"])
            elif remaining > 1:
                guide_say(SAY["more_to_go"].format(remaining=number_word(remaining).capitalize()))

    if len(exemplars) < MIN_ENROLL_EXEMPLARS:
        if guided:
            guide_say(SAY["not_enough"])
        raise ValueError(
            f"Only {len(exemplars)} clear recording(s) captured; need at least "
            f"{MIN_ENROLL_EXEMPLARS}. Try again somewhere quieter."
        )

    # --- takes that sound unlike the rest: offer (or, with the helper, just do) one more go ---
    outliers = find_outlier_takes(exemplars)
    if outliers:
        print("\nSome takes look inconsistent with the rest of the recordings:")
        for idx in outliers:
            print(f"  - Take {specs[idx][0]} ({exemplars[idx]['volume']} volume)")

        if guided:
            # hands-free: nobody is at the keyboard to answer y/N
            guide_say(SAY["redo_intro"])
            redo = True
        else:
            print("This can be normal for loud takes, or it can mean noise/mic issues.")
            redo = input("Re-record any of these takes now? [y/N]: ").strip().lower() == "y"

        if redo:
            for idx in outliers:
                take_num, phrase, volume = specs[idx]
                if guided:
                    audio = capture_take(take_num, total, phrase, volume, redo=True)
                else:
                    print(f'\nRe-recording take {take_num} ({volume} volume):\n  "{phrase}"')
                    audio = record_take(volume)
                if audio is not None:
                    exemplars[idx]["vector"] = get_embedding(model, audio).tolist()

            outliers = find_outlier_takes(exemplars)
            if outliers:
                print("\nNote: some takes are still flagged after re-recording. Keeping them as-is.")

    # --- save ---
    profile = build_profile(person, exemplars, outliers)
    save_profile(person, profile)

    print("\n" + "=" * 60)
    print(f"Enrolled: {person}")
    print(f"Samples: {profile['n_samples']}")
    print(f"Mean enrollment similarity: {profile['enrollment_similarity']['mean_pairwise']:.4f}")
    print(f"Profile: {profile_path(person)}")
    print("=" * 60 + "\n")

    if guided:
        guide_say(SAY["finished_flagged" if outliers else "finished"])
    return 0


# =============================================================================
# 5. TEST: who is speaking, and is that allowed?
# =============================================================================


def run_test(args):
    global stt, tts

    ensure_npu_model(args.backend)

    phrase = args.phrase.strip() if args.phrase else None

    if not args.no_transcript:
        try:
            stt = load_stt(args.stt_model)  # pay the (slow) load up front, not mid-test
        except RuntimeError as e:
            if phrase is not None:
                raise  # can't confirm a phrase without a transcript
            print(f"WARNING: {e}\nContinuing without transcripts.\n", file=sys.stderr)

    if args.speak:
        try:
            tts = load_tts()
        except RuntimeError as e:  # speech output is a convenience, never a requirement
            print(f"WARNING: {e}\nContinuing without speech output.\n", file=sys.stderr)

    model = load_model(args.backend)

    # --- enrolled profiles ---
    # Profiles from a different model are skipped: embeddings from different models live in
    # unrelated spaces, so mixing them gives meaningless scores and corrupts calibration.
    profiles = {}
    for person in sorted(p.stem for p in PROFILES_DIR.glob("*.json")):
        data = load_profile(person)
        if data.get("model_source") != MODEL_SOURCE:
            print(
                f"WARNING: skipping '{person}' — enrolled with model "
                f"'{data.get('model_source')}', but this script uses '{MODEL_SOURCE}'. "
                f"Re-train this person to use them."
            )
            continue
        profiles[person] = data

    if not profiles:
        print(
            "No usable enrolled speakers. Train someone first:\n"
            "  python voice_id.py train --name NAME",
            file=sys.stderr,
        )
        return 1

    # --- decision threshold, self-calibrated from the enrollment data alone ---
    # Leave-one-exemplar-out: score each stored exemplar against its own person (without it)
    # and against everyone else, then pick the threshold where false accepts ~ false rejects.
    people = list(profiles)
    threshold = FALLBACK_THRESHOLD
    if len(people) < 2:
        print(
            f"Only one enrolled speaker — can't self-calibrate a threshold from impostor "
            f"data. Using fallback threshold {FALLBACK_THRESHOLD:.3f}.\n"
        )
    else:
        genuine, impostor = [], []
        for person in people:
            exemplars = exemplar_vectors(profiles[person])
            for i, probe in enumerate(exemplars):
                rest = np.delete(exemplars, i, axis=0)
                own_centroid = rest.mean(axis=0)
                own_centroid /= np.linalg.norm(own_centroid) + 1e-9
                own_max = max(cosine_similarity(probe, e) for e in rest)
                genuine.append(combined_score(cosine_similarity(probe, own_centroid), own_max))

                for other in people:
                    if other == person:
                        continue
                    other_centroid = np.array(profiles[other]["centroid"])
                    other_max = max(
                        cosine_similarity(probe, e) for e in exemplar_vectors(profiles[other])
                    )
                    impostor.append(
                        combined_score(cosine_similarity(probe, other_centroid), other_max)
                    )

        genuine, impostor = np.array(genuine), np.array(impostor)
        best_gap = None
        for t in np.linspace(0, 1, 500):
            far = np.mean(impostor >= t)  # impostors let in
            frr = np.mean(genuine < t)  # genuine speakers turned away
            if best_gap is None or abs((2.0 * far) - frr) < best_gap:
                best_gap, threshold, eer = abs((2.0 * far) - frr), float(t), float((far + frr) / 2)
        print(
            f"Self-calibrated threshold: {threshold:.3f} (estimated EER: {eer * 100:.1f}%)\n"
            f"Note: this is calibrated from enrollment data only — treat it "
            f"as a starting point, not a validated production threshold.\n"
        )

    print(f"Loaded {len(profiles)} enrolled speaker(s): {', '.join(profiles)}\n")

    # --- test clips, until told to stop ---
    while True:
        if phrase is not None:
            print(f'Please say: "{phrase}"')
            say(SAY["please_say"].format(phrase=phrase))
        audio = record_clip("Press ENTER to start recording a test clip...")
        print()

        # Gate: reject clips too quiet, clipped or noisy to score fairly.
        issues = check_audio_quality(audio, MIN_RMS_WHISPER)
        # rough signal-to-noise: the loudest half of the 20 ms frames vs. the quietest tenth
        frame_len = int(0.02 * SAMPLE_RATE)
        energies = np.sort(
            [np.mean(audio[i : i + frame_len] ** 2) for i in range(0, len(audio) - frame_len, frame_len)]
        )
        noise_floor = np.mean(energies[: max(1, len(energies) // 10)])
        signal_energy = np.mean(energies[len(energies) // 2 :])
        snr = 100.0 if noise_floor <= 1e-12 else float(10 * np.log10(signal_energy / noise_floor))
        if not issues and snr < MIN_ACCEPTABLE_SNR_DB:
            issues = [
                f"background noise too high (estimated SNR ~{snr:.1f}dB, "
                f"need >= {MIN_ACCEPTABLE_SNR_DB:.1f}dB)"
            ]
        if issues:
            print(f"Clip rejected: {'; '.join(issues)}\n")
            say(SAY["try_again"])
            print("Please try again.\n")
            continue

        # Who is it? Score the clip against every enrolled profile.
        probe = get_embedding(model, audio)
        scores = {}
        for person, data in profiles.items():
            centroid_sim = cosine_similarity(probe, np.array(data["centroid"]))
            max_exemplar_sim = max(cosine_similarity(probe, e) for e in exemplar_vectors(data))
            scores[person] = {
                "centroid": centroid_sim,
                "max_exemplar": max_exemplar_sim,
                "combined": combined_score(centroid_sim, max_exemplar_sim),
            }

        combined = np.array([scores[p]["combined"] for p in people])
        probs = np.exp(combined / TEMPERATURE)
        probs /= probs.sum()
        best = people[int(np.argmax(combined))]
        best_score = scores[best]["combined"]
        confidence = float(probs[int(np.argmax(combined))]) * 100
        person = best if best_score >= threshold else None  # None = nobody we know

        print(f"(estimated SNR: {snr:.1f}dB)")
        print("Per-person scores (centroid / max_exemplar / combined):")
        for p, s in sorted(scores.items(), key=lambda kv: -kv[1]["combined"]):
            print(f"  {p}: {s['centroid']:.3f} / {s['max_exemplar']:.3f} / {s['combined']:.3f}")

        if person is None:
            print(
                f"\nSpeaker: NOT RECOGNIZED (closest is {best}: score {best_score:.3f} "
                f"< threshold {threshold:.3f})"
            )
        else:
            # with a single enrolled speaker the softmax "confidence" is always 100%, so don't show it
            extra = f", confidence {confidence:.1f}%" if len(profiles) > 1 else ""
            print(f"\nSpeaker: {person} (score {best_score:.3f} >= threshold {threshold:.3f}{extra})")

        # What did they say? Free transcription; the expected phrase is never given to the recognizer.
        heard = None
        if stt is not None:
            try:
                heard = stt.transcribe(audio)
                print(f'Heard: "{heard}"' if heard else "Heard: (no speech recognized)")
            except Exception as e:
                print(f"Transcript unavailable: {e}")

        phrase_ok = True
        if phrase is not None:
            if heard is None:
                phrase_ok = False
                print("Phrase: could not be verified (no transcript)")
            else:
                similarity = phrase_similarity(phrase, heard)
                phrase_ok = similarity >= PHRASE_MATCH_THRESHOLD
                print(
                    f"Phrase: {'MATCH' if phrase_ok else 'MISMATCH'} (similarity {similarity:.2f}, "
                    f"needs >= {PHRASE_MATCH_THRESHOLD:.2f})"
                )

        # Verdict
        if person is None:
            reason = "speaker not recognized"
        elif not phrase_ok:
            reason = "phrase could not be verified" if heard is None else "phrase did not match"
        else:
            reason = None

        if reason is None:
            print(f"\nResult: ALLOWED ({person})")
        else:
            print(f"\nResult: NOT ALLOWED ({reason})")

        # Rolling enrollment: fold this clip into the person's profile, but only if it was
        # allowed AND the match was genuinely strong, not just the best of a weak field.
        if reason is None and best_score >= MIN_COMBINED_SCORE_TO_LEARN:
            profile = load_profile(person)
            similarity = cosine_similarity(probe, np.array(profile["centroid"], dtype=np.float32))
            if similarity < UPDATE_SIMILARITY_THRESHOLD:
                # second, independent gate: never drag a profile toward an impostor
                print(
                    f"  (skipped profile update: centroid similarity "
                    f"{similarity:.3f} below acceptance gate)"
                )
            else:
                exemplars = profile["exemplars"] + [
                    {
                        "vector": probe.tolist(),
                        "volume": "adaptive",
                        "source": "adaptive",
                        "similarity_to_centroid_at_accept": similarity,
                    }
                ]
                exemplars = exemplars[-MAX_EXEMPLARS:]  # oldest are dropped first
                profile = build_profile(person, exemplars, find_outlier_takes(exemplars))
                save_profile(person, profile)
                profiles[person] = profile
                print(
                    f"  (profile updated: {profile['n_samples']} samples, "
                    f"centroid similarity {similarity:.3f})"
                )

        if reason is None:
            say(SAY["allowed"].format(name=person.replace("_", " ")))
        else:
            say(SAY["not_allowed"])

        again = input("\nTest another clip? [Y/n]: ").strip().lower()
        print()
        if again == "n":
            return 0


# =============================================================================
# 6. DOWNLOAD: fetch every model ahead of time
# =============================================================================


def run_download(args):
    """Fetch the float speaker model (required) and the speech models (optional)."""
    load_model("cpu")  # downloads + checks that it loads; raises RuntimeError on failure
    if npu_model_path().exists():
        print(f"Found quantized NPU model: {npu_model_path().name}")
    else:
        print(f"No NPU model yet ({npu_model_path().name}): make it with `python voice_id.py tune`.")
    for loader, label in ((lambda: load_stt(args.stt_model), "speech-to-text"), (load_tts, "text-to-speech")):
        try:
            loader().close()
        except RuntimeError as e:
            print(f"WARNING: {label} model not available: {e}\n", file=sys.stderr)
    print("Models ready.")
    return 0


def run_bench(args):
    """Time the speaker model on each backend that is available here."""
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
        model.run(chunk)  # warm-up
        times = []
        for _ in range(BENCH_RUNS):
            t0 = time.perf_counter()
            model.run(chunk)
            times.append((time.perf_counter() - t0) * 1000)
        print(f"[{backend}] {length} frames: median {np.median(times):.1f} ms, "
              f"min {min(times):.1f} ms over {BENCH_RUNS} runs\n")
    return 0


# =============================================================================
# 6b. TUNE: make the int8 NPU model (runs on the board)
# =============================================================================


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
            pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
            with wave.open(str(directory / f"rec_{stamp}_{saved:03d}.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SAMPLE_RATE)
                w.writeframes(pcm.tobytes())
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


def run_tune(args):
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
            env = dict(os.environ, VOICE_ID_IN_QUANT_VENV="1")
            return subprocess.call([str(helper), str(Path(__file__).resolve())] + argv, env=env)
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


# =============================================================================
# 7. COMMAND LINE
# =============================================================================


def main(argv=None):
    """CLI entry point. Returns a process exit code."""
    parser = argparse.ArgumentParser(
        prog="voice_id.py",
        description="Enroll (train) and identify (test) speakers live from the microphone.",
        epilog="Run `python voice_id.py MODE --help` to see the options of one mode.",
    )
    modes = parser.add_subparsers(dest="mode", required=True, metavar="MODE")
    raw = argparse.RawDescriptionHelpFormatter  # keep the example blocks as written

    train = modes.add_parser(
        "train",
        formatter_class=raw,
        help="enroll a person by recording takes with the microphone",
        description="Enroll a person: you are guided through five short sentences "
        "(one of them said louder). Takes about two minutes.",
        epilog="examples:\n"
        "  python voice_id.py train --name alice\n"
        "  python voice_id.py train --name alice --speak",
    )
    train.add_argument("-n", "--name", help="person's name (prompted if omitted)")
    train.add_argument(
        "--speak",
        action="store_true",
        help="voice helper: says each sentence, listens hands-free (no key presses) and "
        "gives spoken feedback (needs speakers and sherpa-onnx; --stt-model picks the "
        "listening model)",
    )

    test = modes.add_parser(
        "test",
        formatter_class=raw,
        help="identify who is speaking (repeats until you stop)",
        description="Record test clips with the microphone; each one is decided ALLOWED or "
        "NOT ALLOWED. Allowed clips also refine that person's profile.",
        epilog="examples:\n"
        "  python voice_id.py test\n"
        '  python voice_id.py test --phrase "open sesame" --speak',
    )
    test.add_argument(
        "-p", "--phrase", help="text the person must say; a wrong phrase is NOT ALLOWED"
    )
    test.add_argument(
        "--no-transcript",
        action="store_true",
        help="skip speech-to-text (no speech model needed; incompatible with --phrase)",
    )
    test.add_argument(
        "--speak",
        action="store_true",
        help="read the --phrase prompt aloud and announce the verdict (needs speakers)",
    )

    download = modes.add_parser(
        "download",
        formatter_class=raw,
        help="download all models now (setup.sh runs this)",
        description="Download the WeSpeaker speaker model and the Whisper / Piper / VAD speech models.",
    )

    bench = modes.add_parser(
        "bench",
        formatter_class=raw,
        help="time the speaker model on CPU and NPU",
        description="Run the speaker model on every backend available here and print timings.",
    )

    tune = modes.add_parser(
        "tune",
        formatter_class=raw,
        help="make the int8 NPU model on this board (records ~30 sentences, ~5 minutes)",
        description="Quantize the speaker model for the NPU, calibrated on speech from this "
        "microphone. Recordings are kept in the calibration folder; run it again with other "
        "people to add their voices.",
        epilog="examples:\n"
        "  python voice_id.py tune\n"
        "  python voice_id.py tune --record 30        (add 30 more sentences, e.g. another person)",
    )
    tune.add_argument("--record", type=int, metavar="N", default=0,
                      help="record N sentences first (default: 30 if the folder is empty, else none)")
    tune.add_argument("--calib-dir", default=str(BASE_DIR / "calibration"),
                      help="folder of calibration WAVs (default: %(default)s)")
    tune.add_argument("--eval-dir", help="separate WAVs for the accuracy check (default: reuse calibration)")
    tune.add_argument("--max-calib", type=int, default=300, help="calibration chunks to use")
    tune.add_argument("--method", choices=("minmax", "percentile", "entropy"), default="minmax",
                      help="range calibration; percentile/entropy often more accurate but need several GB RAM")
    tune.add_argument("--per-tensor", dest="per_channel", action="store_false",
                      help="per-tensor weights instead of per-channel: slightly less accurate, but the "
                      "most widely supported kind on NPUs; try it if `bench` shows no NPU speed-up")

    for p in (train, test, bench):
        p.add_argument(
            "--backend",
            choices=BACKEND_CHOICES,
            default=BACKEND_DEFAULT,
            help="where the speaker model runs: auto = NPU if available and a quantized model "
            "exists, else CPU (default: %(default)s)",
        )

    for p in (train, test, download):
        p.add_argument(
            "--stt-model",
            choices=STT_MODEL_CHOICES,
            default=STT_MODEL,
            help=f"speech-to-text model (default: {STT_MODEL}); tiny.en lightest, base.en/small.en more accurate but slower",
        )

    args = parser.parse_args(argv)
    if args.mode == "test" and args.phrase and args.no_transcript:
        parser.error("--phrase needs transcription; remove --no-transcript")

    try:
        if args.mode == "train":
            return run_train(args)
        if args.mode == "download":
            return run_download(args)
        if args.mode == "bench":
            return run_bench(args)
        if args.mode == "tune":
            return run_tune(args)
        return run_test(args)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        for model in (tts, stt):  # release the speech models
            if model is not None:
                with contextlib.suppress(Exception):
                    model.close()


if __name__ == "__main__":
    sys.exit(main())
