"""
The enrollment voice helper (train --speak): talks, listens, coaches. Nothing to press or type.

guide_say()      always printed, and spoken too if there is a speaker
listen()         hands-free capture of one answer or take, with a transcript when Whisper is loaded
ask_yes_no()     ask a question aloud, understand "yes" / "no"
ask_name()       ask for the person's name aloud and confirm it
capture_take()   one usable take, retrying with spoken advice between attempts

spoken_name() and heard_yes_no() are pure text helpers (what Whisper heard -> a name / yes / no).
"""

import re
import time

import stt
import tts
from audio import check_audio_quality
from config import (
    ENROLL_PHRASE_THRESHOLD,
    GUIDE_END_SILENCE_SECONDS,
    GUIDE_FIRST_SPEECH_SECONDS,
    GUIDE_LISTEN_DELAY,
    GUIDE_LISTEN_SECONDS,
    GUIDE_MAX_ATTEMPTS,
    MIN_DURATION,
    MIN_RMS_NORMAL,
    MIN_RMS_WHISPER,
    SAMPLE_RATE,
)
from listen import listen_for_speech
from phrases import SAY, VOLUME_HINTS, number_word
from scoring import phrase_similarity
from timing import fmt_duration, out

_YES = {"yes", "yeah", "yep", "yup", "correct", "right", "sure", "okay", "ok", "affirmative", "replace"}
_NO = {"no", "nope", "nah", "wrong", "incorrect", "negative", "cancel", "not", "keep", "don't"}
_NAME_LEAD = re.compile(
    r"^(?:(?:hello|hi|hey)\s+)?(?:my name is|my name's|name is|i am|i'm|it is|it's|this is|call me)\s+",
    re.IGNORECASE,
)


def spoken_name(heard):
    """A name from what was heard: 'My name is mary ann.' -> 'Mary Ann' ('' if nothing usable)."""
    text = " ".join(re.findall(r"[A-Za-z']+", heard or ""))
    text = _NAME_LEAD.sub("", text)
    return " ".join(w.capitalize() for w in text.split()[:3])


def heard_yes_no(heard):
    """
    True for yes, False for no, None if it was neither (or both, so "that is not right" is
    unclear rather than a yes).
    """
    words = set(re.findall(r"[a-z']+", (heard or "").lower()))
    yes, no = bool(words & _YES), bool(words & _NO)
    return True if yes and not no else False if no and not yes else None


# How long the last spoken line, the last wait for speech and the last transcription took, so the
# "Heard:" line can say where the time went (the guide prints a line before it speaks it).
_spent = {"spoke": None, "listened": None, "transcribed": None}


def timing_note():
    """'[spoke 14.2 s, listened 7.7 s, transcribed 6.3 s]' for the parts that happened."""
    parts = [f"{label} {fmt_duration(_spent[key])}"
             for key, label in (("spoke", "spoke"), ("listened", "listened"), ("transcribed", "transcribed"))
             if _spent[key] is not None]
    return f"[{', '.join(parts)}]" if parts else ""


def guide_say(text, pieces=None):
    """
    The enrollment helper's voice: always printed, and spoken too if there is a speaker.
    `pieces` (from tts.template_pieces) is the same line as cached clips joined in memory: used
    when the line has a name or a sentence in it, so nothing is rendered whole.
    """
    out(f"  Guide: {text}")
    started = time.perf_counter()
    if tts.available():
        tts.say_pieces(pieces) if pieces else tts.say(text)
        _spent["spoke"] = time.perf_counter() - started
    else:
        _spent["spoke"] = None


def guide_say_key(key, **fields):
    """Say SAY[key] with its {fields} filled in: printed whole, spoken from joined clips."""
    guide_say(SAY[key].format(**fields), tts.template_pieces(SAY[key], **fields))


def listen():
    """
    Hands-free capture of one answer or take: returns (audio, heard).

    audio is None if nothing was said. heard is what Whisper transcribed, or None when there is
    no speech-to-text (then the words can't be checked). The window opens after
    GUIDE_LISTEN_DELAY (the helper has just spoken: let the echo die down), gives up after
    GUIDE_FIRST_SPEECH_SECONDS of quiet, and closes GUIDE_END_SILENCE_SECONDS after speech ends.
    """
    started = time.perf_counter()
    audio = listen_for_speech(
        max_wait=GUIDE_FIRST_SPEECH_SECONDS,
        max_seconds=GUIDE_LISTEN_SECONDS,
        end_silence=GUIDE_END_SILENCE_SECONDS,
        delay=GUIDE_LISTEN_DELAY,
    )
    _spent["listened"], _spent["transcribed"] = time.perf_counter() - started, None
    if audio is None:
        return None, ""
    if not stt.available():
        return audio, None
    started = time.perf_counter()
    heard = stt.transcribe(audio)
    _spent["transcribed"] = time.perf_counter() - started
    return audio, heard


def ask_yes_no(question, attempts=3, pieces=None):
    """Ask aloud and understand the answer. Anything unclear after `attempts` counts as no."""
    for attempt in range(attempts):
        if attempt == 0:
            guide_say(question, pieces)
        else:
            guide_say(SAY["say_yes_no"])
        _, heard = listen()
        out(f"  Heard: {heard!r} {timing_note()}")
        answer = heard_yes_no(heard)
        if answer is not None:
            return answer
    return False


def ask_name(attempts=3):
    """Ask for the person's name aloud and have them confirm it. None if it never worked."""
    guide_say(SAY["ask_name"])
    for _ in range(attempts):
        _, heard = listen()
        name = spoken_name(heard)
        out(f"  Heard: {heard!r} {timing_note()}")
        if not name:
            guide_say(SAY["name_unclear"])
            continue
        if ask_yes_no(SAY["confirm_name"].format(name=name),
                      pieces=tts.template_pieces(SAY["confirm_name"], name=name)):
            guide_say_key("name_confirmed", name=name)  # say the name back, so they hear it was taken
            return name
        guide_say(SAY["ask_name_again"])
    guide_say(SAY["name_failed"])
    return None


def capture_take(number, total, phrase, volume, redo=False):
    """
    Get one usable take with the voice helper, coaching the person between attempts.

    A recording that is too quiet, clipped or empty is never accepted. One that is clean
    but whose words don't match (accents, a small speech model) is kept as a last resort
    after GUIDE_MAX_ATTEMPTS: the model is text-independent, so the audio is still good.
    Without speech-to-text the words are not checked.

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
            # spoken as cached clips: the counted line, the hint, "Please say:" and the sentence itself
            # (all rendered ahead of time), not one never-seen string made on the spot
            clips = list(intro) + tts.template_pieces(SAY["please_say"], phrase=phrase)
            guide_say(" ".join(intro + [SAY["please_say"].format(phrase=phrase)]), clips)
        else:
            guide_say(SAY["retry"].format(advice=advice, phrase=phrase),
                      tts.template_pieces(SAY["retry"], advice=advice, phrase=phrase))

        audio, heard = listen()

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
            out(f"  Heard: {heard!r} (match {score:.2f}, needs >= {ENROLL_PHRASE_THRESHOLD:.2f}) {timing_note()}")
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
