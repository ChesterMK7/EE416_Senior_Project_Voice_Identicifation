"""
train: enroll a person (build / overwrite their voice profile).

Records one take per sentence in phrases.ENROLL_TAKES, embeds each, offers a redo of takes that
sound unlike the rest, and saves voice_profiles/<person>.json. With --speak the guide helper
(guide.py) talks the person through it entirely by voice: nothing to press or type.
"""


import time

import stt
import tts
import vad
from audio import record_take
from config import MIN_ENROLL_EXEMPLARS, SAMPLE_RATE
from guide import ask_name, ask_yes_no, capture_take, guide_say, guide_say_key
from phrases import ENROLL_TAKES, SAY, VOLUME_HINTS, number_word
from profiles import build_profile, profile_path, safe_name, save_profile
from retrain import ensure_npu_model, ensure_npu_speech
from scoring import find_outlier_takes
from timing import fmt_duration, log, out
from speaker import get_embedding, load_model


def run_train(args):
    started = time.perf_counter()
    ensure_npu_model(args.backend)
    if args.speak:
        ensure_npu_speech(args, want_tts=True, want_stt=True)

    # The voice helper (--speak): once started, nothing is pressed or typed. It listens with the
    # voice-activity detector, speaks its prompts, and asks its questions (name, overwrite) aloud.
    # Speech-to-text is what understands the answers and checks the words; without it the helper
    # still listens and talks, but needs --name, and asks the overwrite question on the keyboard.
    guided = args.speak
    if guided:
        try:
            stt.load(args.stt_model)  # pay the (slow) load up front, not mid-enrollment
        except RuntimeError as e:
            log(
                f"WARNING: {e}\nNo speech-to-text: the words won't be checked and spoken answers "
                f"can't be understood (give --name).\n")
        try:
            tts.load()
        except RuntimeError as e:
            log(f"WARNING: {e}\nNo spoken prompts: they will only be printed.\n")
        vad.load()

    model = load_model(args.backend)

    # --- who is being enrolled ---
    name = args.name
    if name is None:
        if guided and stt.available():
            name = ask_name()
            if name is None:
                raise ValueError("Couldn't get a name by voice; start again with --name NAME.")
        else:
            name = input("Name to enroll: ").strip()
            if not name:
                out("Name can't be empty.")
                return 0
    person = safe_name(name)  # safe for a filename
    if not person:
        raise ValueError("Name must contain at least one letter, digit, '-' or '_'.")
    if profile_path(person).exists():
        if guided and stt.available():
            label = person.replace("_", " ")
            replace = ask_yes_no(SAY["overwrite"].format(name=label),
                                 pieces=tts.template_pieces(SAY["overwrite"], name=label))
        else:
            confirm = input(f"'{person}' is already enrolled. Overwrite their profile? [y/N]: ")
            replace = confirm.strip().lower() == "y"
        if not replace:
            out("Cancelled.")
            if guided:
                guide_say(SAY["cancelled"])
            return 0

    # --- record one take per sentence ---
    total = len(ENROLL_TAKES)
    out(f"\nEnrolling '{person}'. {total} short sentences to say.\n")
    if guided:
        guide_say_key("welcome", name=person.replace("_", " "), total=number_word(total))

    exemplars = []
    specs = []  # (take number, sentence, volume) for each exemplar, same order
    for take_num, (phrase, volume) in enumerate(ENROLL_TAKES, start=1):
        out(f"Recording {take_num}/{total} (volume: {volume}):")
        out(f'  "{phrase}"')
        if volume in VOLUME_HINTS:
            out(f"  ({VOLUME_HINTS[volume][0]})")

        if guided:
            audio = capture_take(take_num, total, phrase, volume)
            if audio is None:
                continue  # couldn't get this one; the profile can do without it
            out(f"  Captured ({len(audio) / SAMPLE_RATE:.2f}s)\n")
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
        out("\nSome takes look inconsistent with the rest of the recordings:")
        for idx in outliers:
            out(f"  - Take {specs[idx][0]} ({exemplars[idx]['volume']} volume)")

        if guided:
            # hands-free: nobody is at the keyboard to answer y/N
            guide_say(SAY["redo_intro"])
            redo = True
        else:
            out("This can be normal for loud takes, or it can mean noise/mic issues.")
            redo = input("Re-record any of these takes now? [y/N]: ").strip().lower() == "y"

        if redo:
            for idx in outliers:
                take_num, phrase, volume = specs[idx]
                if guided:
                    audio = capture_take(take_num, total, phrase, volume, redo=True)
                else:
                    out(f'\nRe-recording take {take_num} ({volume} volume):\n  "{phrase}"')
                    audio = record_take(volume)
                if audio is not None:
                    exemplars[idx]["vector"] = get_embedding(model, audio).tolist()

            outliers = find_outlier_takes(exemplars)
            if outliers:
                out("\nNote: some takes are still flagged after re-recording. Keeping them as-is.")

    # --- save ---
    profile = build_profile(person, exemplars, outliers, model.source)
    save_profile(person, profile)
    try:  # just their name clip: "Allowed. Welcome," was made once for everyone
        tts.precache(tts.verdict_lines([person]))  # their name in every line it is spoken in
    except RuntimeError as e:
        log(f"WARNING: could not make the spoken welcome for {person}: {e}")

    print("\n" + "=" * 60)
    print(f"Enrolled: {person}")
    print(f"Samples: {profile['n_samples']}")
    print(f"Mean enrollment similarity: {profile['enrollment_similarity']['mean_pairwise']:.4f}")
    print(f"Profile: {profile_path(person)}")
    print(f"Took: {fmt_duration(time.perf_counter() - started)} in total (model loading and your speaking included)")
    print("=" * 60 + "\n")

    if guided:
        guide_say(SAY["finished_flagged" if outliers else "finished"])
    return 0
