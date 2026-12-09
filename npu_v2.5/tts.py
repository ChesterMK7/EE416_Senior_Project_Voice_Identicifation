"""
Text-to-speech: a Piper voice through sherpa-onnx, optionally with its vocoder on the NPU.

    tts.load()        load the shared voice (downloads on first use); raises RuntimeError
    tts.available()   True once loaded
    tts.say(text)     speak (blocking). Lines already rendered come from the WAV cache, instantly
    tts.say_template(key, **fields)  any SAY line with a {name} / {phrase} / {advice}, made of cached
                      clips joined in memory: the fixed parts are rendered once for everybody and
                      each value (a name, a sentence) is its own short clip (see template_pieces)
    tts.say_allowed(name)  the welcome, via say_template
    tts.close()       release it

build() makes a TextToSpeech without making it the shared one (used by `download`, `bench`).
TextToSpeech.render(text) makes sure a line is in the cache (config.TTS_CACHE) and returns its WAV.

The cache key is the voice, speaker, speed and the exact text, nothing else, so a line rendered
once (by `download`, or the first time it is spoken) is replayed on every later run.
"""

import hashlib
import os
import re
import wave

import numpy as np

from config import (
    MODEL_DIR,
    SPEECH_THREADS,
    TTS_CACHE,
    TTS_CACHE_MAX,
    TTS_JOIN_GAP,
    TTS_MODEL,
    TTS_SPEAKER_ID,
    TTS_SPEED,
    USE_NPU_TTS,
    _SHERPA_RELEASES,
)
from fetch import fetch_archive
from sherpa import get_sherpa
from timing import log

CACHE_DIR = MODEL_DIR / "tts_cache"


def voice_dir():
    return MODEL_DIR / "piper" / TTS_MODEL


def cache_path(text, speed=None):
    """Where the rendered WAV of `text` lives. Same voice + speed + text -> same file, every run."""
    speed = TTS_SPEED if speed is None else speed
    key = f"{TTS_MODEL}|{TTS_SPEAKER_ID}|{float(speed):.3f}|{text}"
    return CACHE_DIR / f"{hashlib.sha1(key.encode('utf8')).hexdigest()[:24]}.wav"


def _read_cached(path):
    """(float32 samples, rate) of a cached WAV at its OWN rate (audio.read_wav would resample)."""
    with wave.open(str(path), "rb") as w:
        rate, n = w.getframerate(), w.getnframes()
        data = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    if len(data) == 0:
        raise ValueError("empty cache file")
    return data, rate


def _write_cached(path, samples, rate):
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1, 1) * 32767).astype(np.int16)
    tmp = path.with_suffix(".part")
    with wave.open(str(tmp), "wb") as w:  # written aside, renamed when complete: no half files
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm.tobytes())
    os.replace(tmp, path)


def _trim_cache():
    files = sorted(CACHE_DIR.glob("*.wav"), key=lambda f: f.stat().st_mtime)
    for old in files[: max(0, len(files) - TTS_CACHE_MAX)]:
        try:
            old.unlink()
        except OSError:
            pass


def join_clips(clips, gap=None):
    """One (samples, rate) from several (samples, rate) clips, with `gap` seconds of silence between."""
    gap = TTS_JOIN_GAP if gap is None else gap
    rate = int(clips[0][1])
    parts = []
    for i, (samples, clip_rate) in enumerate(clips):
        samples = np.asarray(samples, dtype=np.float32)
        if int(clip_rate) != rate:  # never happens with one voice; cheap insurance if it ever does
            samples = np.interp(np.linspace(0, len(samples) - 1, max(1, int(len(samples) * rate / clip_rate))),
                                np.arange(len(samples)), samples).astype(np.float32)
        if i and gap > 0:
            parts.append(np.zeros(int(rate * gap), dtype=np.float32))
        parts.append(samples)
    return np.concatenate(parts), rate


class TextToSpeech:
    """Wraps an engine with .generate(text, sid, speed) -> .samples, .sample_rate."""

    def __init__(self, engine=None, factory=None):
        self._engine, self._factory = engine, factory

    @property
    def engine(self):
        """The model, loaded on first use: a run where every line is already cached never loads it."""
        if self._engine is None and self._factory is not None:
            self._engine = self._factory()
        return self._engine

    @engine.setter
    def engine(self, value):
        self._engine = value

    def synthesize(self, text, speed=None):
        """(samples, rate) from the cache if present, else from the engine (and cached)."""
        speed = TTS_SPEED if speed is None else speed
        path = cache_path(text, speed)
        if TTS_CACHE and path.exists():
            try:
                return _read_cached(path)
            except Exception:  # corrupt/partial file: drop it and render again
                path.unlink(missing_ok=True)
        out = self.engine.generate(text, sid=TTS_SPEAKER_ID, speed=speed)
        samples = np.asarray(out.samples, dtype=np.float32)
        rate = int(out.sample_rate)
        if samples.size == 0 or rate <= 0:
            raise RuntimeError("the voice produced no audio (is the model file complete?)")
        if TTS_CACHE:
            try:
                _write_cached(path, samples, rate)
                _trim_cache()
            except OSError as e:
                log(f"Warning: could not cache '{text[:40]}': {e}")
        return samples, rate

    def render(self, text, speed=None):
        """Make sure `text` is cached. Returns the WAV path (None if caching is off)."""
        self.synthesize(text, speed)
        return cache_path(text, speed) if TTS_CACHE else None

    def check(self):
        """Raise RuntimeError if the voice loads but makes no sound."""
        out = self.engine.generate("Test.", sid=TTS_SPEAKER_ID, speed=1.0)
        if len(out.samples) == 0 or int(out.sample_rate) <= 0:
            raise RuntimeError("the text-to-speech voice produced no audio")

    def say(self, text, speed=None):
        import audio

        samples, rate = self.synthesize(text, speed)  # raises a clear error before any sound card
        audio.play(samples, rate)
        audio.get_sd().wait()

    def say_pieces(self, texts, speed=None):
        """Speak several cached lines back to back as ONE buffer (one play call, no gap jitter)."""
        import audio

        samples, rate = join_clips([self.synthesize(t, speed) for t in texts])
        audio.play(samples, rate)
        audio.get_sd().wait()

    def wait(self):
        import audio

        audio.get_sd().wait()

    def stop(self):
        import audio

        audio.get_sd().stop()

    def close(self):
        self._engine = self._factory = None


def _make_engine(folder):
    """sherpa's OfflineTts for the voice; with the int8 NPU vocoder if it was made."""
    sherpa_onnx = get_sherpa()
    import tts_split

    model_files = sorted(f for f in folder.glob("*.onnx") if f.name.count(".") == 1)
    if not model_files:
        raise RuntimeError(f"no voice .onnx file in {folder}")
    src = model_files[0]

    def sherpa_tts(model, threads):
        return sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(model), tokens=str(folder / "tokens.txt"),
                    data_dir=str(folder / "espeak-ng-data")),
                num_threads=threads, provider="cpu")))

    front_file, dec_file = tts_split.front_path(src), tts_split.dec_path(src)
    if USE_NPU_TTS and front_file.exists() and dec_file.exists():
        try:
            session, npu = tts_split.load_decoder(dec_file)
            front = sherpa_tts(front_file, SPEECH_THREADS)
            engine = tts_split.SplitEngine(front, session, int(front.sample_rate), npu)
            log(f"Text-to-speech: split voice, vocoder on {'the NPU' if npu else 'the CPU'}.")
            return engine
        except Exception as e:  # fall back to the plain voice rather than no voice
            log(f"WARNING: int8 vocoder not usable ({e}); using the plain voice.")
    return sherpa_tts(src, SPEECH_THREADS)


def build_engine():
    """Load the voice model (downloads on first use). Raises RuntimeError."""
    log(f"Loading text-to-speech voice ({TTS_MODEL})...")
    folder = voice_dir()
    try:
        fetch_archive(
            f"{_SHERPA_RELEASES}/tts-models/{TTS_MODEL}.tar.bz2",
            folder,
            keep=lambda n: n.endswith(".onnx") or n.endswith("tokens.txt")
            or n.endswith(".json") or n.startswith("espeak-ng-data/"),
        )
    except RuntimeError as e:
        raise RuntimeError(f"Could not get the voice '{TTS_MODEL}': {e}") from e
    try:
        engine = _make_engine(folder)
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"Could not load the voice at {folder}: {e}") from e
    log("Voice loaded.\n")
    return engine


def build():
    """A TextToSpeech with the model loaded now (used by `download`, `bench`, `tune`)."""
    return TextToSpeech(build_engine())


# --- every line the program can say ---


def person_label(person):
    """How a profile's file name is spoken: Mary_Ann -> Mary Ann (the same rule check.py uses)."""
    return person.replace("_", " ")


# Fields whose value is open-ended (a name, a sentence to read, a piece of advice): they are spoken
# from their own cached clip and joined to the fixed parts of the line. Every other {field}
# (counts) is a known set, so it is just filled in and the whole line is cached.
OPEN_FIELDS = ("name", "phrase", "advice")
_FIELD = re.compile(r"\{(\w+)\}")


def _fill_known(template, **fields):
    """Fill the closed fields, leave {name} / {phrase} / {advice} in place."""
    values = {k: v for k, v in fields.items() if k not in OPEN_FIELDS}
    return _FIELD.sub(lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0), template)


def template_pieces(template, **fields):
    """
    A line cut into the clips that are joined to say it. "Hello {name}. I'll help you." with
    name="Mary Ann" -> ["Hello", "Mary Ann.", "I'll help you."]. The fixed parts are the same for
    everybody (rendered once, ahead of time); only the value clips differ. Punctuation that
    followed the field travels with its clip, and a value with none gets a full stop, so every
    clip ends the way a sentence does. With no open field the line is one clip.
    Values left out of `fields` stay as "{name}" etc.: that is how the fixed parts are listed.
    """
    text = _fill_known(template, **fields)
    parts = _FIELD.split(text)  # text, field, text, field, ..., text
    pieces = []
    for i in range(0, len(parts), 2):
        before = parts[i]
        if i:  # text after a field: its leading punctuation belongs to the field's clip
            lead = re.match(r"^[^\w\s]*", before).group(0)
            before = before[len(lead):]
            value = fields.get(parts[i - 1])
            if value is not None:
                value = str(value).strip()
                pieces.append(value + (lead or ("" if value[-1:] in ".?!" else ".")))
            else:
                pieces.append("{" + parts[i - 1] + "}" + lead)
        if before.strip():
            pieces.append(before.strip())
    return pieces


def say_template(key, **fields):
    """Speak SAY[key] filled in with `fields`, from cached clips joined in memory."""
    from phrases import SAY

    if _current is None:
        raise RuntimeError("text-to-speech is not loaded")
    if not TTS_CACHE:  # no cache: one render of the whole line is cheaper than several
        _current.say(SAY[key].format(**{k: fields.get(k, "") for k in _FIELD.findall(SAY[key])}))
    else:
        _current.say_pieces(template_pieces(SAY[key], **fields))


def allowed_pieces(person):
    """The clips whose playback is the welcome (\"Access granted. Welcome, <name>.\")."""
    from phrases import SAY

    return template_pieces(SAY["allowed"], name=person_label(person))


def fixed_pieces(template, **known):
    """The parts of a line that never change: what to cache ahead of time. ({name} etc. dropped.)"""
    return [p for p in template_pieces(template, **known) if "{" not in p]


def lead_lines():
    """The parts of the welcome that do not depend on who it is."""
    from phrases import SAY

    return fixed_pieces(SAY["allowed"])


def person_lines(people):
    """Every clip that has somebody's name in it: the welcome, the questions, the greetings."""
    from phrases import SAY, number_word, ENROLL_TAKES

    lines = []
    for person in people:
        label = person_label(person)
        for key in ("allowed", "confirm_name", "name_confirmed", "overwrite"):
            lines += [p for p in template_pieces(SAY[key], name=label) if label in p]
        lines += [p for p in template_pieces(SAY["welcome"], name=label, total=number_word(len(ENROLL_TAKES)))
                  if label in p]
    return list(dict.fromkeys(lines))


def verdict_lines(people=None):
    """What test mode says: the retry line, the refusal, the cue, the shared welcome, and one name clip per person."""
    from phrases import SAY

    lines = [SAY["try_again"], SAY["not_allowed"], SAY["listening"]] + lead_lines()
    for p in (enrolled() if people is None else people):
        lines += person_lines([p])
    return list(dict.fromkeys(lines))


def enrolled():
    from config import PROFILES_DIR

    return sorted(f.stem for f in PROFILES_DIR.glob("*.json")) if PROFILES_DIR.exists() else []


def expected_lines():
    """
    Everything with a known wording, so the first run of train / test speaks instantly:
    the verdicts, every SAY line with no blanks, the counted lines, the fixed parts of every line
    that has a name / sentence / advice in it, the five enrollment sentences themselves, the
    volume hints, and a name clip for each enrolled person. Only a brand-new name (heard
    in train --speak) is made on the spot, as one short clip.
    """
    from phrases import ENROLL_TAKES, SAY, VOLUME_HINTS, number_word

    lines = verdict_lines()
    lines += [t for t in SAY.values() if "{" not in t]
    total = len(ENROLL_TAKES)
    for n in range(1, total + 1):
        lines.append(SAY["sentence"].format(number=number_word(n), total=number_word(total)))
        lines.append(SAY["sentence_redo"].format(number=number_word(n)))
    for remaining in range(2, total):
        lines.append(SAY["more_to_go"].format(remaining=number_word(remaining).capitalize()))
    for key in ("welcome", "confirm_name", "name_confirmed", "overwrite", "please_say", "retry"):
        lines += fixed_pieces(SAY[key], total=number_word(total))
    lines += [hint[1] for hint in VOLUME_HINTS.values()]
    lines += [phrase for phrase, _ in ENROLL_TAKES]  # read aloud as "Please say:" + the sentence
    return list(dict.fromkeys(lines))  # no repeats, same order


def precache(lines=None, voice=None):
    """
    Render the lines that are not cached yet; lines already there cost nothing. With no
    arguments that is expected_lines(), so editing a message in phrases.py or enrolling a new
    person makes exactly the new lines. Returns how many were rendered.
    """
    if not TTS_CACHE:
        return 0
    lines = expected_lines() if lines is None else list(lines)
    missing = [t for t in lines if not cache_path(t).exists()]
    if not missing:
        return 0
    temporary = None
    voice = voice or _current
    if voice is None:
        voice = temporary = TextToSpeech(factory=build_engine)
    done = 0
    try:
        log(f"Rendering {len(missing)} spoken line(s) so they play instantly from now on...")
        for i, text in enumerate(missing, 1):
            try:
                voice.render(text)
                done += 1
            except RuntimeError:
                raise  # no voice at all: stop, the caller reports it
            except Exception as e:  # noqa: BLE001 - one bad line must not stop the rest
                log(f"WARNING: could not render '{text[:50]}': {e}")
        log(f"Spoken lines ready ({done} new).\n")
    finally:
        if temporary is not None:
            temporary.close()
    return done


# --- the shared instance the rest of the program uses ---

_current = None


def load():
    """
    Make the shared voice and make sure every line the program can say is cached. When all of
    them already are (the normal case), the model itself is not loaded: it waits for a line
    that is not in the cache.
    """
    global _current
    _current = TextToSpeech(factory=build_engine)
    try:
        precache()
    except RuntimeError as e:  # a missing voice is reported when something needs it
        log(f"WARNING: could not pre-render the spoken lines: {e}")
    return _current


def available():
    return _current is not None


def say(text, speed=None):
    if _current is None:
        raise RuntimeError("text-to-speech is not loaded")
    _current.say(text, speed)


def say_pieces(texts):
    """Speak several cached lines back to back as one buffer."""
    if _current is None:
        raise RuntimeError("text-to-speech is not loaded")
    _current.say_pieces(texts)


def say_allowed(person):
    """Speak the welcome for `person` (a profile name like Mary_Ann) from its cached clips."""
    say_template("allowed", name=person_label(person))


def wait():
    if _current is not None:
        _current.wait()


def stop():
    if _current is not None:
        _current.stop()


def close():
    global _current
    if _current is not None:
        _current.close()
        _current = None
