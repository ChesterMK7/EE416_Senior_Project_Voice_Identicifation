"""download: fetch every model ahead of time (setup.sh runs this)."""


import stt
import tts
import vad
from speaker import load_model, npu_model_path
from timing import log


def fixed_lines():
    """Everything the program says whose wording is known (see tts.expected_lines)."""
    return tts.expected_lines()


def run_download(args):
    """Fetch the float speaker model (required) and the speech models (optional)."""
    load_model("cpu")  # downloads + checks that it loads; raises RuntimeError on failure
    if npu_model_path().exists():
        print(f"Found quantized NPU model: {npu_model_path().name}")
    else:
        print(f"No NPU model yet ({npu_model_path().name}): make it with `python voice_id.py tune`.")
    try:
        stt.build(args.stt_model).close()
    except RuntimeError as e:
        log(f"WARNING: speech-to-text model not available: {e}\n")
    try:
        voice = tts.build()
        tts.precache(voice=voice)
        voice.close()
    except RuntimeError as e:
        log(f"WARNING: text-to-speech model not available: {e}\n")
    try:
        vad.fetch_model()
    except RuntimeError as e:
        log(f"WARNING: voice-activity model not available: {e}\n")
    print("Models ready.")
    return 0
