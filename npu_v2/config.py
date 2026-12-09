"""
Settings: paths, model choices and every tunable threshold. No code runs from here.

Everything lives next to these scripts, so results don't depend on where you run them from.
Other modules do `from config import NAME` for what they need.
"""

from pathlib import Path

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
# Changing EMBED_MODEL changes the model source, so profiles made with another model are skipped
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
# Stored in every profile as `model_source`. speaker.load_model() builds it from this prefix and
# adds ":int8-npu" for the quantized model, because its embeddings are not identical to the
# float model's, so profiles are not shared between them (see SpeakerModel.source).
MODEL_SOURCE_PREFIX = "wespeaker-onnx:voxceleb"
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
MAX_EXEMPLARS = 100  # per person: the RAM block and the stored profile hold this many; past it the oldest learned clip is replaced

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

# --- profiles in RAM ---
# `test` reads every profile from disk ONCE, into fixed-size memory (MAX_EXEMPLARS slots per
# person, allocated up front), and checks against that. Learning overwrites the oldest slot,
# so RAM neither grows nor shrinks while running. A profile is written to disk right after every
# change (atomically: a crash leaves the old file or the new one, never half of one), so a crash
# between clips loses nothing.
#   1 = write on every change   N = every N changes   0 = only when `test` exits
PROFILE_FLUSH_EVERY = 1

# --- rolling enrollment: when may a clip change a profile? ---
# `test` can fold a clip back into the speaker's profile, but only if it passes EVERY gate below;
# otherwise it is just tested and forgotten. These are deliberately tighter than the accept
# threshold: letting someone in is not the same as trusting them to reshape the profile, and a
# wrong learn is lasting (it moves what "alice" sounds like, and each learn builds on the last).
# The numbers are starting points chosen without real recordings: every gate's value and the
# value it needed is printed for each allowed clip, so tune them from real use.
MIN_COMBINED_SCORE_TO_LEARN = 0.75  # absolute floor on the score (was 0.60)...
LEARN_MARGIN_OVER_THRESHOLD = 0.15  # ...and at least this far above the accept threshold
LEARN_MIN_LEAD_OVER_RUNNER_UP = 0.15  # the winner's score must beat the next person's by this
# Similarity to the ENROLLED voice (the centroid of the takes made by `train`, which learning
# never moves, so a slow run of near-misses can't drag the profile away). Must be at least
# this (was 0.50) and not much worse than the person's own enrolled takes are against it:
UPDATE_SIMILARITY_THRESHOLD = 0.70
LEARN_ANCHOR_SLACK = 0.05  # allowed shortfall below the person's own worst enrolled take
# The takes made by `train` are never replaced by learned clips. Once a profile is full, the
# oldest LEARNED clip goes; if only enrolled takes are left, nothing more is learned.
PROTECT_ENROLLED_TAKES = True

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

# --- listening for speech (`test` waits for someone to talk; guided enrollment uses it too) ---
# Audio is kept from VAD_SPEECH_LEAD before the first detected speech to VAD_SPEECH_TAIL after
# the last, so the start of the first word isn't cut off.
LISTEN_MAX_SECONDS = 15.0  # one utterance is cut off here (Whisper reads at most 30 s)
LISTEN_END_SILENCE_SECONDS = 1.0  # this much quiet after speech ends the utterance
LISTEN_MIN_SPEECH_SECONDS = 0.5  # less speech than this (a click, a cough) is ignored, not tested
# Fallback detector, used only when the Silero VAD (via sherpa-onnx) isn't available: a block
# counts as speech when it is this many times louder than the quietest recent blocks, and at
# least as loud as MIN_RMS_WHISPER.
ENERGY_VAD_RATIO = 3.0

# --- features (WeSpeaker takes 80-dim Kaldi fbank, not raw audio) ---

NUM_MEL_BINS = 80
FRAME_LENGTH_MS = 25.0
FRAME_SHIFT_MS = 10.0
# The NPU model has a fixed input length (NPUs want static shapes): 300 frames = about 3 s.
# `tune` bakes this into the model; load_model() reads it back from the model's input shape.
NPU_FRAMES = 300
CHUNK_HOP_FRACTION = 0.5  # long clips: chunks overlap by this much (0.5 = half a chunk)
MAX_CHUNKS = 6  # long clips: at most this many chunks are embedded (spread evenly)
MIN_FRAMES = 20  # 10 ms each; fewer than this is too short to embed
