"""download: fetch every model ahead of time (setup.sh runs this)."""


import stt
import tts
import vad
from speaker import load_model, npu_model_path
from timing import log


def run_download(args):
    """Fetch the float speaker model (required) and the speech models (optional)."""
    load_model("cpu")  # downloads + checks that it loads; raises RuntimeError on failure
    if npu_model_path().exists():
        print(f"Found quantized NPU model: {npu_model_path().name}")
    else:
        print(f"No NPU model yet ({npu_model_path().name}): make it with `python voice_id.py tune`.")
    for loader, label in ((lambda: stt.build(args.stt_model), "speech-to-text"), (tts.build, "text-to-speech")):
        try:
            loader().close()
        except RuntimeError as e:
            log(f"WARNING: {label} model not available: {e}\n")
    try:
        vad.fetch_model()
    except RuntimeError as e:
        log(f"WARNING: voice-activity model not available: {e}\n")
    print("Models ready.")
    return 0
