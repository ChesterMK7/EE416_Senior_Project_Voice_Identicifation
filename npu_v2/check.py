"""
check (the `test` mode): who is speaking, and is that ALLOWED?

It listens for activity: nothing is pressed or typed. When someone starts talking, the clip
runs from just before the first word to the end of their speech (listen.py), and that clip is
tested. Then it listens again. Ctrl+C stops it.

A speaker the profiles can't identify is NOT ALLOWED, and so is a wrong phrase when --phrase
is given. Without --phrase what was said is still transcribed and printed, but it is never
judged: the voice alone decides. The verdict is spoken either way (--no-speak silences it). Allowed clips also refine that person's profile (rolling enrollment).

Profiles are read from disk once (store.py) and checked from RAM; learned clips go to disk
in batches, and always when this exits.

Results go to stdout in the compact form from report.py (or --json); progress notes, warnings
and the calibrated threshold go to stderr. So `check ... 2>/dev/null` is just the results.

    evaluate_clip()  one clip in, one result dict out (no printing, no prompts)
    maybe_learn()    fold an allowed, strongly matching clip into the profile (in RAM)
    run_check()      load everything, then check clips: listen for speech, or --wav files
"""

import sys

import time

import stt
import tts
import vad
from audio import quality_report, read_wav
from config import (
    GUIDE_LISTEN_DELAY,
    LISTEN_MIN_SPEECH_SECONDS,
    MIN_RMS_WHISPER,
    PHRASE_MATCH_THRESHOLD,
    SAMPLE_RATE,
    PROFILES_DIR,
)
from learning import maybe_learn
from listen import listen_for_speech
from phrases import SAY
from report import format_json, format_result
from retrain import ensure_npu_model
from scoring import (
    calibrate_threshold,
    phrase_similarity,
    pick_speaker,
    score_against_profiles,
)
from speaker import get_embedding, load_model
from store import ProfileStore, format_bytes
from timing import clock, log, timed


def evaluate_clip(audio, model, profiles, threshold, phrase=None, source=None):
    """
    Decide one clip. Returns (result, probe): `result` is a dict with every value that went
    into the decision, `probe` is the clip's embedding (None if the clip was rejected).

    result keys:
      source        label for the clip (a file name, or None for the microphone)
      quality       {rms, min_rms, snr_db, min_snr_db, issues}
      closest       the most similar enrolled person
      speaker       that person if the score passed the threshold, else None
      centroid, max_exemplar, score   similarities to `closest` (score = the blend that is judged)
      threshold     the score needed
      confidence    softmax % across enrolled people, or None with only one enrolled
      text          what Whisper heard ("" = nothing recognized), or None if not transcribed
      phrase        None, or {similarity, needed, match} (never the secret phrase itself)
      learn         filled in by learning.maybe_learn() for an ALLOWED clip, else None:
                    {updated, note, and every gate's value and what it needed}
      time          when the clip was decided, HH:MM:SS.mmm
      clip_seconds  length of the clip
      timing        seconds each part took: quality, embed, score, transcribe (None if not
                    transcribed), learn and write (added by maybe_learn), process (the total,
                    clip in -> decision and learning done); the listening loop adds "listened"
      decision      "ALLOWED" | "NOT ALLOWED" | "RETRY" (clip unusable: record again)
      reason        why not allowed / retry, else None
      scores        {person: {centroid, max_exemplar, combined}}
    """
    quality_started = time.perf_counter()
    result = {
        "source": source,
        "quality": quality_report(audio, MIN_RMS_WHISPER),
        "closest": None, "speaker": None,
        "centroid": None, "max_exemplar": None, "score": None, "threshold": threshold,
        "confidence": None, "text": None, "phrase": None, "learn": None,
        "decision": None, "reason": None, "scores": {},
        "time": None, "clip_seconds": len(audio) / SAMPLE_RATE, "timing": {},
    }
    timing = result["timing"]
    started = time.perf_counter()
    timing["quality"] = started - quality_started
    if result["quality"]["issues"]:
        result["decision"] = "RETRY"
        result["reason"] = "; ".join(result["quality"]["issues"])
        timing["process"] = time.perf_counter() - quality_started
        result["time"] = clock()
        return result, None

    # Who is it? Score the clip against every enrolled profile.
    step = time.perf_counter()
    probe = get_embedding(model, audio)
    timing["embed"] = time.perf_counter() - step
    step = time.perf_counter()
    scores = score_against_profiles(probe, profiles)
    closest, best_score, confidence, person = pick_speaker(scores, threshold)
    timing["score"] = time.perf_counter() - step
    result.update(
        closest=closest, speaker=person, scores=scores, score=best_score,
        centroid=scores[closest]["centroid"], max_exemplar=scores[closest]["max_exemplar"],
        # with a single enrolled speaker the softmax "confidence" is always 100%: don't report it
        confidence=confidence if len(profiles) > 1 else None,
    )

    # What did they say? Free transcription; the expected phrase is never given to the recognizer.
    heard = None
    timing["transcribe"] = None
    if stt.available():
        step = time.perf_counter()
        try:
            heard = stt.transcribe(audio)
        except Exception as e:
            log(f"Transcript unavailable: {e}")
        timing["transcribe"] = time.perf_counter() - step
    result["text"] = heard

    phrase_ok = True
    if phrase is not None:
        similarity = None if heard is None else phrase_similarity(phrase, heard)
        phrase_ok = similarity is not None and similarity >= PHRASE_MATCH_THRESHOLD
        result["phrase"] = {
            "similarity": similarity,  # the expected phrase itself is never put in a result
            "needed": PHRASE_MATCH_THRESHOLD, "match": phrase_ok,
        }

    if person is None:
        result["reason"] = "speaker not recognized"
    elif not phrase_ok:
        result["reason"] = "phrase could not be verified" if heard is None else "phrase did not match"
    result["decision"] = "NOT ALLOWED" if result["reason"] else "ALLOWED"
    timing["process"] = time.perf_counter() - quality_started
    result["time"] = clock()
    return result, probe


def _emit(result, args):
    print(format_json(result) if args.json else format_result(result, verbose=args.verbose))
    if not args.json:
        print()
    sys.stdout.flush()


def run_check(args):
    ensure_npu_model(args.backend)

    phrase = args.phrase.strip() if args.phrase else None

    # Speech-to-text always runs (unless --no-transcript), so what was said is always printed.
    # It only affects the decision when --phrase is given: then the words must match too.
    if not args.no_transcript:
        try:
            with timed("speech-to-text model"):
                stt.load(args.stt_model)  # pay the (slow) load up front, not mid-test
        except RuntimeError as e:
            if phrase is not None:
                raise  # can't confirm a phrase without a transcript
            log(f"WARNING: {e}\nContinuing without transcripts.\n")

    if getattr(args, "speak", False) and not args.wav:  # file checks are silent
        try:
            with timed("text-to-speech voice"):
                tts.load()
        except RuntimeError as e:  # speech output is a convenience, never a requirement
            log(f"WARNING: {e}\nContinuing without speech output.\n")

    if not args.wav:
        with timed("voice-activity detector"):
            vad.load()  # pay the load up front: the microphone is listened to from the first moment

    with timed("speaker model"):
        model = load_model(args.backend)

    # --- enrolled profiles: read from disk once, then everything below uses RAM only ---
    store = ProfileStore(model.source, flush_every=args.flush_every)
    for person, source in store.load():
        log(
            f"WARNING: skipping '{person}': enrolled with model '{source}', but this run uses "
            f"'{model.source}'. Re-train this person to use them.")
    profiles = store.profiles
    if not profiles:
        log(
            f"No usable enrolled speakers in {PROFILES_DIR}. Train someone first:\n"
            "  python voice_id.py train --name NAME")
        return 1
    log(store.describe_ram())
    ram_at_load = store.ram_report()["array_bytes"]

    # --- decision threshold, self-calibrated from the enrollment data alone ---
    with timed("threshold calibration"):
        threshold, eer = calibrate_threshold(profiles)
    if eer is None:
        log(f"threshold {threshold:.3f} (fallback: only one enrolled speaker, no impostor data "
              f"to calibrate from)")
    else:
        log(f"threshold {threshold:.3f} (self-calibrated from enrollment data, estimated EER "
              f"{eer * 100:.1f}%: a starting point, not a validated production threshold)")
    log(f"enrolled: {', '.join(profiles)}\n")

    learn = not args.no_learn and not args.wav  # file checks must be repeatable: never change profiles

    try:
        return _check_clips(args, model, store, threshold, phrase, learn)
    finally:
        store.flush()  # whatever was learned since the last write; nothing changed = no write
        r = store.ram_report()
        log(
            f"profiles RAM at exit: arrays {format_bytes(r['array_bytes'])} "
            f"({'unchanged' if r['array_bytes'] == ram_at_load else 'CHANGED'} since load); "
            f"disk reads {r['disk_reads']}, writes {r['disk_writes']}")


def _check_clips(args, model, store, threshold, phrase, learn):
    profiles = store.profiles

    # --- clips from files ---
    if args.wav:
        not_allowed = 0
        for path in args.wav:
            result, probe = evaluate_clip(read_wav(path), model, profiles, threshold, phrase, source=str(path))
            if result["decision"] != "ALLOWED":
                not_allowed += 1
            _emit(result, args)
        return 3 if not_allowed else 0

    # --- clips from the microphone: listen for speech, test it, listen again ---
    try:
        while True:
            # The phrase is a secret the person must already know: it is never printed or spoken.
            log("Listening...")
            listening = time.perf_counter()
            audio = listen_for_speech(min_speech=LISTEN_MIN_SPEECH_SECONDS, delay=GUIDE_LISTEN_DELAY)
            listened = time.perf_counter() - listening

            result, probe = evaluate_clip(audio, model, profiles, threshold, phrase)
            result["timing"]["listened"] = listened
            if learn and probe is not None:
                maybe_learn(result, probe, store)
            _emit(result, args)

            if tts.available():
                with timed("spoke the verdict"):
                    if result["decision"] == "RETRY":
                        tts.say(SAY["try_again"])
                    elif result["decision"] == "ALLOWED":
                        tts.say(SAY["allowed"].format(name=result["speaker"].replace("_", " ")))
                    else:
                        tts.say(SAY["not_allowed"])

            if args.once:
                return 0 if result["decision"] == "ALLOWED" else 3
    except KeyboardInterrupt:
        log("Stopped listening.")
        return 0
