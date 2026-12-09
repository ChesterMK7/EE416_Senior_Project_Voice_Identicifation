# code split 60% claude / 40% Human
# idea split 90% human / 10% claude

"""
Voice identification, live from the microphone. Entry point; the work lives in one file each:

    python voice_id.py train [--name NAME] [--speak] [--stt-model M]           train.py
    python voice_id.py test  [--phrase TEXT] [--no-speak] [--no-transcript]       check.py
                             [--wav FILE ...] [--json] [--verbose] [--once] [--no-learn] [--flush-every N]
    python voice_id.py download          (fetch all models ahead of time)      download.py
    python voice_id.py tune [--models M ...] (make int8 models: speaker NPU model; tts/vad/stt) retrain.py
    python voice_id.py bench             (time every stage: speaker model, VAD, Whisper, Piper) bench.py

`check` is an alias of `test`, and `retrain` of `tune`.

train and test also take --backend auto|npu|cpu (default auto). On a board with the NPU but no
tuned model yet, they run `tune` first, automatically, once.

train = enroll a person (build / overwrite their voice profile); with --speak it is all by voice
test  = listen for speech and decide who is speaking and whether that is ALLOWED: a speaker
        the profiles can't identify is NOT ALLOWED, and so is a wrong phrase when --phrase
        is given. Nothing is pressed or typed; Ctrl+C stops it.

test prints one compact block per clip (the values it needed, the values it got, the decision)
on stdout and everything else on stderr; --json prints one JSON object per clip instead.
`test --wav a.wav b.wav` checks recordings from files, with no microphone and no profile changes.
test reads the profiles from disk once into fixed-size RAM (store.py), checks from RAM, and writes a
profile back right after every change (--flush-every); the RAM cost is printed on stderr.
An allowed clip changes a profile only if it passes every learning gate (learning.py): the score,
the lead over the runner-up, and the similarity to the ENROLLED voice. The `profile:` line says why
not; --verbose lists every gate's value and requirement. Enrolled takes are never replaced.
Every progress line on stderr is stamped with the clock time and the time since the previous line,
and every result has a `time:` and a `timing:` line (listened / embed / transcribe / learn / write /
total), or `time` and `timing` in --json.

Shared pieces: config.py (settings) phrases.py (wording) audio.py (mic, WAV, clip checks;
all capture is converted to 16 kHz by mic_resample) features.py speaker.py stt.py tts.py
scoring.py profiles.py store.py learning.py timing.py report.py guide.py listen.py vad.py fetch.py sherpa.py

exit codes: 0 ok (test: stopped with Ctrl+C), 1 error, 2 bad arguments, 3 test --wav / --once:
a clip was NOT ALLOWED, 130 interrupted
"""

import argparse
import contextlib
import sys

import stt
import tts
from bench import run_bench
from check import run_check
from config import (
    BACKEND_CHOICES,
    BACKEND_DEFAULT,
    BASE_DIR,
    PROFILE_FLUSH_EVERY,
    STT_MODEL,
    STT_MODEL_CHOICES,
)
from download import run_download
from retrain import run_retrain
from train import run_train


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
        help="voice helper: nothing to press or type once started. It says each sentence, "
        "listens for you, gives spoken feedback, and (without --name) asks your name and the "
        "overwrite question aloud. Needs speakers; speech-to-text (--stt-model) lets it "
        "understand answers and check your words",
    )

    test = modes.add_parser(
        "test",
        aliases=["check"],
        formatter_class=raw,
        help="listen for speech and identify who is speaking (until Ctrl+C)",
        description="Listen on the microphone: when someone starts talking, their speech is "
        "tested and decided ALLOWED or NOT ALLOWED, then it listens again. Nothing to press "
        "or type. Allowed clips also refine that person's profile.",
        epilog="examples:\n"
        "  python voice_id.py test\n"
        '  python voice_id.py test --phrase "open sesame"\n'
        "  python voice_id.py test --wav clip1.wav clip2.wav --json 2>/dev/null",
    )
    test.add_argument(
        "-p", "--phrase", help="text the person must also say; a wrong phrase is NOT ALLOWED (without it, what they said is shown but not judged)"
    )
    test.add_argument(
        "--no-transcript",
        action="store_true",
        help="skip speech-to-text (faster; incompatible with --phrase). By default what was said "
        "is always transcribed and printed; it only affects the verdict when --phrase is given",
    )
    test.add_argument(
        "--speak",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="announce each verdict aloud, ALLOWED or NOT ALLOWED (and read the --phrase prompt "
        "if there is one). On by default; --no-speak silences it (needs speakers)",
    )
    test.add_argument(
        "--wav",
        nargs="+",
        metavar="FILE",
        help="check these 16-bit WAV files instead of the microphone (no prompts, profiles are "
        "never changed; exit code 3 if any clip is NOT ALLOWED)",
    )
    test.add_argument(
        "--json",
        action="store_true",
        help="print one JSON object per clip instead of the text block",
    )
    test.add_argument(
        "--verbose",
        action="store_true",
        help="also print every enrolled person's scores and every learning gate's value",
    )
    test.add_argument(
        "--once",
        action="store_true",
        help="test the first thing heard and stop (exit code 3 if NOT ALLOWED)",
    )
    test.add_argument(
        "--flush-every",
        type=int,
        metavar="N",
        default=PROFILE_FLUSH_EVERY,
        help="write a profile to disk after every N changes (1 = every change, 0 = only when "
        "test exits; default: %(default)s)",
    )
    test.add_argument(
        "--no-learn",
        action="store_true",
        help="don't fold allowed clips back into the person's profile",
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
        help="time every stage (speaker model on CPU and NPU, features, VAD, Whisper, Piper)",
        description="Time each stage on this machine and print the results: the speaker model on every backend available here, then feature extraction, the voice-activity detector, speech-to-text and text-to-speech (the last three are skipped if their models are missing).",
    )

    tune = modes.add_parser(
        "tune",
        aliases=["retrain"],
        formatter_class=raw,
        help="make the int8 NPU model on this board (records ~30 sentences, ~5 minutes)",
        description="Quantize the speaker model for the NPU, calibrated on speech from this "
        "microphone. Recordings are kept in the calibration folder; run it again with other "
        "people to add their voices.",
        epilog="examples:\n"
        "  python voice_id.py tune\n"
        "  python voice_id.py tune --record 30        (add 30 more sentences, e.g. another person)",
    )
    tune.add_argument("--models", nargs="+", choices=("speaker", "stt", "tts", "vad", "all"),
                      default=["speaker"],
                      help="what to make int8: speaker (default, calibrated, needs the microphone), "
                      "tts (Piper voice), vad (Silero), stt (Citrinet CTC for the NPU; uses the calibration recordings), or all")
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

    for p in (train, test, download, bench):
        p.add_argument(
            "--stt-model",
            choices=STT_MODEL_CHOICES,
            default=STT_MODEL,
            help=f"speech-to-text model (default: {STT_MODEL}); tiny.en lightest, base.en/small.en more accurate but slower",
        )

    args = parser.parse_args(argv)
    mode = {"check": "test", "retrain": "tune"}.get(args.mode, args.mode)
    if mode == "test" and args.phrase and args.no_transcript:
        parser.error("--phrase needs transcription; remove --no-transcript")

    handlers = {
        "train": run_train,
        "test": run_check,
        "download": run_download,
        "bench": run_bench,
        "tune": run_retrain,
    }
    try:
        return handlers[mode](args)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        for speech in (tts, stt):  # release the speech models
            with contextlib.suppress(Exception):
                speech.close()


if __name__ == "__main__":
    sys.exit(main())
