"""
Tests that need no microphone, no PortAudio, no mic_resample, no model download and no
sherpa-onnx:   python -m pytest test_voice_id.py -q

They cover the decision maths (scoring.py), the clip gate (audio.py), the whole per-clip
decision (check.evaluate_clip, with a fake embedder and a fake transcriber), the exact text
and JSON a test run prints (report.py), profile storage, and the CLI wiring.
"""

import json
import os
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import audio as audio_mod
import check
import profiles
import report
import scoring
import stt
import store as store_mod
import voice_id
from store import Profile, ProfileStore
import config
import fetch
import guide
import learning
import listen as listen_mod
import phrases
import timing
import tts
import vad
from config import FALLBACK_THRESHOLD, MAX_EXEMPLARS, PHRASE_MATCH_THRESHOLD, SAMPLE_RATE


# ---------- helpers ----------


def unit(*v):
    v = np.array(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def profile_dict(person, *vectors, source="test-model"):
    """A profile as `train` saves it to disk."""
    ex = [{"vector": v.tolist(), "volume": "normal", "source": "enroll"} for v in vectors]
    return profiles.build_profile(person, ex, [], source)


def make_profile(person, *vectors, source="test-model"):
    """The same profile as the RAM object that `check` scores against."""
    return Profile.from_dict(profile_dict(person, *vectors, source=source))


def tone(seconds=2.0, amp=0.3, noise=0.0005, seed=0):
    """Speech-like clip: tone bursts with quiet gaps (so the SNR estimate is healthy)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    gate = (np.sin(2 * np.pi * 2 * t) > 0).astype(np.float32)
    return (amp * np.sin(2 * np.pi * 220 * t) * gate + rng.normal(0, noise, len(t))).astype(np.float32)


class FakeSTT:
    def __init__(self, text):
        self.text = text

    def transcribe(self, _audio):
        return self.text

    def close(self):
        pass


@pytest.fixture(autouse=True)
def no_speech_models():
    stt._current = None
    yield
    stt._current = None


@pytest.fixture
def two_people():
    return {
        "alice": make_profile("alice", unit(1, 0, 0), unit(1, .1, 0), unit(1, 0, .1)),
        "bob": make_profile("bob", unit(0, 1, 0), unit(.1, 1, 0), unit(0, 1, .1)),
    }


@pytest.fixture
def probe_is(monkeypatch):
    """Make the 'embedding' of any clip a chosen vector."""
    def set_vector(v):
        monkeypatch.setattr(check, "get_embedding", lambda model, audio: v)
    return set_vector


# ---------- scoring ----------


def test_cosine_similarity():
    assert scoring.cosine_similarity(unit(1, 0), unit(1, 0)) == pytest.approx(1.0)
    assert scoring.cosine_similarity(unit(1, 0), unit(0, 1)) == pytest.approx(0.0, abs=1e-6)


def test_combined_score_weights():
    assert scoring.combined_score(1.0, 0.0) == pytest.approx(0.4)
    assert scoring.combined_score(0.0, 1.0) == pytest.approx(0.6)


def test_pick_speaker_allows_above_threshold_only(two_people):
    scores = scoring.score_against_profiles(unit(1, .05, 0), two_people)
    closest, best, conf, person = scoring.pick_speaker(scores, threshold=0.5)
    assert (closest, person) == ("alice", "alice") and best > 0.9 and conf > 90
    closest, best, conf, person = scoring.pick_speaker(scores, threshold=0.999)
    assert closest == "alice" and person is None  # closest is still reported


def test_confidence_is_100_with_one_person():
    only = {"alice": make_profile("alice", unit(1, 0), unit(1, .1))}
    scores = scoring.score_against_profiles(unit(1, 0), only)
    assert scoring.pick_speaker(scores, 0.5)[2] == pytest.approx(100.0)


def test_calibrate_threshold(two_people):
    one = {"alice": two_people["alice"]}
    assert scoring.calibrate_threshold(one) == (FALLBACK_THRESHOLD, None)
    threshold, eer = scoring.calibrate_threshold(two_people)
    assert 0.0 <= threshold <= 1.0 and 0.0 <= eer <= 1.0


def test_phrase_similarity():
    assert scoring.phrase_similarity("Open sesame!", "open sesame") == 1.0
    assert scoring.phrase_similarity("It\u2019s me", "its me") < 1.0
    assert scoring.phrase_similarity("open sesame", "open the door please") < PHRASE_MATCH_THRESHOLD
    assert scoring.phrase_similarity("open sesame", "") == 0.0


def test_find_outlier_takes():
    vectors = [unit(1, 0, 0), unit(1, .05, 0), unit(1, 0, .05), unit(0, 0, 1)]
    ex = [{"vector": v.tolist()} for v in vectors]
    assert scoring.find_outlier_takes(ex) == [3]


# ---------- audio gate ----------


def test_quality_report_accepts_a_good_clip():
    q = audio_mod.quality_report(tone())
    assert q["issues"] == [] and q["snr_db"] > q["min_snr_db"]


def test_quality_report_rejects_quiet_and_noisy():
    assert "too quiet" in audio_mod.quality_report(tone(amp=0.0, noise=0.0001))["issues"][0]
    steady_noise = np.random.default_rng(1).normal(0, 0.05, SAMPLE_RATE * 2).astype(np.float32)
    assert "background noise" in audio_mod.quality_report(steady_noise)["issues"][0]


# ---------- the whole per-clip decision ----------


def decide(profs, phrase=None, text=None):
    if text is not None:
        stt._current = FakeSTT(text)
    threshold = 0.5
    return check.evaluate_clip(tone(), None, profs, threshold, phrase)[0]


def test_allowed(two_people, probe_is):
    probe_is(unit(1, .02, 0))
    r = decide(two_people)
    assert (r["decision"], r["speaker"], r["reason"]) == ("ALLOWED", "alice", None)
    assert r["score"] >= r["threshold"] and r["confidence"] > 90 and r["text"] is None


def test_not_recognized(two_people, probe_is):
    probe_is(unit(0, 0, 1))  # nobody like this
    r = decide(two_people)
    assert (r["decision"], r["speaker"], r["reason"]) == ("NOT ALLOWED", None, "speaker not recognized")
    assert r["closest"] in two_people and r["score"] < r["threshold"]


def test_phrase_match_and_mismatch(two_people, probe_is):
    probe_is(unit(1, .02, 0))
    ok = decide(two_people, phrase="open sesame", text="open sesame")
    assert ok["decision"] == "ALLOWED" and ok["phrase"]["match"] and ok["phrase"]["similarity"] == 1.0
    bad = decide(two_people, phrase="open sesame", text="close the window")
    assert bad["decision"] == "NOT ALLOWED" and bad["reason"] == "phrase did not match"
    assert bad["speaker"] == "alice"  # the voice was fine; only the phrase failed


def test_phrase_without_transcript_is_not_allowed(two_people, probe_is):
    probe_is(unit(1, .02, 0))
    r = decide(two_people, phrase="open sesame")  # no stt loaded
    assert r["decision"] == "NOT ALLOWED" and r["reason"] == "phrase could not be verified"
    assert r["phrase"]["similarity"] is None and r["text"] is None


def test_bad_audio_is_retry_and_never_embedded(two_people, monkeypatch):
    monkeypatch.setattr(check, "get_embedding", lambda *a: pytest.fail("must not embed a rejected clip"))
    r, probe = check.evaluate_clip(np.zeros(SAMPLE_RATE * 2, np.float32), None, two_people, 0.5)
    assert r["decision"] == "RETRY" and "too quiet" in r["reason"] and probe is None


# ---------- exactly what gets printed ----------


def allowed_result(two_people, probe_is):
    probe_is(unit(1, .02, 0))
    return decide(two_people, phrase="open sesame", text="open sesame")


def test_text_output_lines(two_people, probe_is):
    lines = report.format_result(allowed_result(two_people, probe_is)).splitlines()
    assert [l.split(":")[0] for l in lines] == [
        "time", "quality", "speaker", "similarity", "confidence", "text", "phrase", "timing", "decision",
    ]
    assert re.fullmatch(r"time:         \d\d:\d\d:\d\d\.\d{3} \(clip 2\.0 s\)", lines[0])
    assert lines[2] == "speaker:      alice"
    assert "PASS" in lines[3] and ">= 0.500" in lines[3]
    assert lines[5] == 'text:         "open sesame"'
    assert lines[6].endswith("MATCH") and lines[-1] == "decision:     ALLOWED (alice)"
    assert lines[-2].startswith("timing:       quality ") and "embed " in lines[-2] and lines[-2].endswith(tuple("s"))
    assert "transcribe " in lines[-2] and "total " in lines[-2]  # the fake transcriber ran


def test_timing_line_lists_only_the_parts_that_ran(two_people, probe_is):
    probe_is(unit(1, .02, 0))
    r = decide(two_people)  # no stt loaded
    assert r["timing"]["transcribe"] is None
    line = [l for l in report.format_result(r).splitlines() if l.startswith("timing:")][0]
    assert "transcribe" not in line and "listened" not in line  # neither happened
    r["timing"]["listened"] = 6.2
    r["timing"]["write"] = 0.031
    line = [l for l in report.format_result(r).splitlines() if l.startswith("timing:")][0]
    assert line.startswith("timing:       listened 6.20 s, quality ") and "write 31 ms" in line and "total " in line


def test_every_stage_is_timed(two_people, probe_is):
    probe_is(unit(1, .02, 0))
    stt._current = FakeSTT("hello")
    r = decide(two_people)
    t = r["timing"]
    assert set(t) == {"quality", "embed", "score", "transcribe", "process"}
    assert all(v >= 0 for v in t.values()) and t["process"] >= t["embed"] + t["score"] + t["transcribe"]
    assert re.fullmatch(r"\d\d:\d\d:\d\d\.\d{3}", r["time"]) and r["clip_seconds"] == pytest.approx(2.0)


def test_json_has_time_and_timing_and_learn(two_people, probe_is):
    probe_is(unit(1, .02, 0))
    r = decide(two_people)
    data = json.loads(report.format_json(r))
    assert set(data["timing"]) >= {"quality", "embed", "score", "process"} and data["learn"] is None
    assert data["clip_seconds"] == 2.0 and data["time"] == r["time"]


def test_timing_helpers(capsys):
    assert timing.fmt_duration(None) == "n/a"
    assert timing.fmt_duration(0.0004) == "0 ms" and timing.fmt_duration(0.412) == "412 ms"
    assert timing.fmt_duration(1.836) == "1.84 s"
    timing.log("first")
    timing.log("second\nmore")
    timing.log("")  # ignored
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 3
    assert re.fullmatch(r"\d\d:\d\d:\d\d\.\d{3} \+ *\d+\.\d{3}s  first", err[0])
    assert err[1].endswith("second") and err[2].strip() == "more" and err[2].startswith(" " * 20)
    sink = {}
    with timing.timed("a stage", sink):
        pass
    with pytest.raises(ValueError):
        with timing.timed("a broken stage"):
            raise ValueError("x")
    err = capsys.readouterr().err
    assert "a stage: " in err and "a broken stage: failed after " in err and "a stage" in sink


def test_progress_goes_to_stderr_and_results_to_stdout(disk, monkeypatch, probe_is, capsys):
    probe_is(unit(1, .02, 0))
    monkeypatch.setattr(check, "listen_for_speech", lambda **kw: tone())
    s = ProfileStore("test-model")
    s.load()
    args = SimpleNamespace(json=False, verbose=False, wav=None, once=True)
    check._check_clips(args, None, s, 0.5, None, True)
    out = capsys.readouterr()
    assert out.out.startswith("time:") and "Listening" not in out.out  # stdout is just the result
    assert re.search(r"\d\d:\d\d:\d\d\.\d{3} \+ *\d+\.\d{3}s  Listening", out.err)


def test_text_output_for_refusals(two_people, probe_is):
    probe_is(unit(0, 0, 1))
    out = report.format_result(decide(two_people))
    assert "speaker:      none (closest: " in out and "FAIL" in out
    assert out.splitlines()[-1] == "decision:     NOT ALLOWED (speaker not recognized)"
    retry = report.format_result(check.evaluate_clip(np.zeros(SAMPLE_RATE * 2, np.float32), None, two_people, 0.5)[0])
    assert retry.splitlines()[1].startswith("quality:      FAIL") and "RETRY" in retry.splitlines()[-1]
    assert retry.splitlines()[-2].startswith("timing:")


def test_one_enrolled_person_has_no_confidence_line(probe_is):
    probe_is(unit(1, 0, 0))
    out = report.format_result(decide({"alice": make_profile("alice", unit(1, 0, 0), unit(1, .1, 0))}))
    assert "confidence" not in out


def test_json_output_is_one_parsable_line(two_people, probe_is):
    line = report.format_json(allowed_result(two_people, probe_is))
    assert "\n" not in line
    data = json.loads(line)
    assert data["decision"] == "ALLOWED" and data["speaker"] == "alice"
    assert set(data) >= {"quality", "score", "threshold", "confidence", "text", "phrase", "scores"}


# ---------- profiles and rolling enrollment ----------


def test_safe_name():
    assert profiles.safe_name("  Ann Lee/../x ") == "Ann_Lee____x"  # dots and slashes can never escape the folder
    assert profiles.safe_name("***") == ""


def test_profile_roundtrip_and_model_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(profiles, "PROFILES_DIR", tmp_path)
    profiles.save_profile("alice", profile_dict("alice", unit(1, 0), unit(1, .1), source="model-A"))
    profiles.save_profile("bob", profile_dict("bob", unit(0, 1), unit(.1, 1), source="model-B"))
    usable, skipped = profiles.load_usable_profiles("model-A")
    assert list(usable) == ["alice"] and skipped == [("bob", "model-B")]
    assert list(tmp_path.glob(".voice_*.tmp")) == []  # no temp files left behind


# ---------- profiles in RAM ----------


@pytest.fixture
def disk(tmp_path, monkeypatch):
    """A profiles folder with alice (3 samples) and bob (3 samples), plus write/read counters."""
    for mod in (profiles, store_mod):
        monkeypatch.setattr(mod, "PROFILES_DIR", tmp_path)
    profiles.save_profile("alice", profile_dict("alice", unit(1, 0, 0), unit(1, .1, 0), unit(1, 0, .1)))
    profiles.save_profile("bob", profile_dict("bob", unit(0, 1, 0), unit(.1, 1, 0), unit(0, 1, .1)))
    monkeypatch.setattr(tts, "precache", lambda *a, **k: 0)  # never render or download a voice in tests
    return tmp_path


def loaded(flush_every=0):
    s = ProfileStore("test-model", flush_every=flush_every)
    s.load()
    return s


def test_ram_copy_equals_storage(disk):
    s = loaded()
    for person in ("alice", "bob"):
        assert s.profiles[person].to_dict() == profiles.load_profile(person)  # exactly the file


def test_disk_is_read_once_and_never_again_while_checking(disk, monkeypatch, probe_is):
    s = loaded()
    assert s.ram_report()["disk_reads"] == 2
    monkeypatch.setattr(store_mod, "load_profile", lambda p: pytest.fail("read the disk"))
    monkeypatch.setattr(profiles, "load_profile", lambda p: pytest.fail("read the disk"))
    probe_is(unit(1, .02, 0))
    threshold, _ = scoring.calibrate_threshold(s.profiles)
    for _ in range(50):
        r, probe = check.evaluate_clip(tone(), None, s.profiles, threshold)
        learning.maybe_learn(r, probe, s)
    assert s.ram_report()["disk_reads"] == 2


def test_ram_never_grows_or_shrinks(disk, probe_is):
    s = loaded()
    people = list(s.profiles)
    blocks = {p: id(s.profiles[p].vector_block) for p in people}
    before = s.ram_report()["array_bytes"]
    rng = np.random.default_rng(0)
    for i in range(MAX_EXEMPLARS + 70):  # far past the last slot
        s.add_sample("alice", unit(*(np.array([1, 0, 0]) + rng.normal(0, .05, 3))), 0.9)
    assert s.ram_report()["array_bytes"] == before
    assert list(s.profiles) == people  # nobody added or removed
    assert {p: id(s.profiles[p].vector_block) for p in people} == blocks  # same memory, written in place
    assert s.profiles["alice"].n == s.profiles["alice"].capacity == MAX_EXEMPLARS


def test_full_block_drops_the_oldest_learned_clip_and_keeps_enrolled_takes(disk):
    s = loaded()
    p = s.profiles["alice"]  # starts with 3 enrolled takes
    marks = [unit(1, 0.001 * (i + 1), 0) for i in range(MAX_EXEMPLARS + 40)]
    for v in marks:
        assert s.add_sample("alice", v, 0.9)
    saved = p.to_dict()["exemplars"]
    assert len(saved) == MAX_EXEMPLARS
    assert [e["source"] for e in saved[:3]] == ["enroll"] * 3  # the enrolled takes are still there
    assert all(e["source"] == "adaptive" for e in saved[3:])
    learned = [e["vector"] for e in saved[3:]]
    assert np.allclose(learned, np.array(marks[-(MAX_EXEMPLARS - 3):]), atol=1e-6)  # newest, oldest first
    assert (p.n_enrolled, p.n_learned) == (3, MAX_EXEMPLARS - 3)


def test_a_profile_full_of_enrolled_takes_learns_nothing(disk):
    profiles.save_profile("full", profile_dict("full", *[unit(1, .001 * i, 0) for i in range(MAX_EXEMPLARS)]))
    s = loaded()
    before = s.profiles["full"].to_dict()
    assert not s.profiles["full"].can_learn()
    assert s.add_sample("full", unit(1, 0, .5), 0.9) is False
    assert s.profiles["full"].to_dict() == before and s.dirty == []


def test_enrolled_takes_can_be_replaced_when_protection_is_off(disk, monkeypatch):
    monkeypatch.setattr(store_mod, "PROTECT_ENROLLED_TAKES", False)
    s = loaded()
    for i in range(MAX_EXEMPLARS + 5):
        s.add_sample("alice", unit(1, 0.001 * (i + 1), 0), 0.9)
    assert s.profiles["alice"].n_enrolled == 0  # the old behaviour: oldest first, enrolled or not


def test_more_samples_on_disk_than_slots_keeps_the_newest(disk):
    vectors = [unit(1, 0.001 * i, 0) for i in range(MAX_EXEMPLARS + 5)]
    profiles.save_profile("carol", profile_dict("carol", *vectors))
    s = loaded()
    p = s.profiles["carol"]
    assert p.n == MAX_EXEMPLARS and np.allclose(p.vectors, np.array(vectors[-MAX_EXEMPLARS:]), atol=1e-6)


def test_writes_are_batched_and_only_for_changed_profiles(disk, monkeypatch):
    writes = []
    real = store_mod.save_profile
    monkeypatch.setattr(store_mod, "save_profile", lambda person, d: (writes.append(person), real(person, d)))
    s = loaded(flush_every=3)
    for _ in range(2):
        s.add_sample("alice", unit(1, .05, 0), 0.9)
    assert writes == [] and s.dirty == ["alice"]  # learned, but disk untouched so far
    s.add_sample("alice", unit(1, .06, 0), 0.9)
    assert writes == ["alice"]  # third change: one write, and bob (unchanged) was not written
    s.flush()
    assert writes == ["alice"]  # nothing changed since: no write


def test_flush_modes(disk, monkeypatch):
    s = loaded(flush_every=1)
    s.add_sample("bob", unit(0, 1, .05), 0.9)
    s.add_sample("bob", unit(0, 1, .06), 0.9)
    assert s.ram_report()["disk_writes"] == 2  # 1 = every change
    s = loaded(flush_every=0)
    for _ in range(5):
        s.add_sample("bob", unit(0, 1, .07), 0.9)
    assert s.ram_report()["disk_writes"] == 0 and s.dirty == ["bob"]  # 0 = only on exit
    s.flush()
    assert s.ram_report()["disk_writes"] == 1


def test_flushed_file_equals_ram_and_reloads(disk):
    s = loaded()
    for i in range(4):
        s.add_sample("alice", unit(1, .02 * (i + 1), 0), 0.8)
    s.flush()
    assert profiles.load_profile("alice") == s.profiles["alice"].to_dict()
    again = loaded()
    assert again.profiles["alice"].to_dict() == s.profiles["alice"].to_dict()
    assert again.profiles["alice"].n == 7


def test_ram_report_numbers(disk):
    r = loaded().ram_report()
    M = MAX_EXEMPLARS
    assert (r["people"], r["samples"], r["slots"]) == (2, 6, 2 * M)
    assert r["array_bytes"] == 2 * (M * 3 * 4 + M + M + M * 8 + M * 4 + 3 * 4)  # exact, from the dtypes
    assert r["traced_bytes"] is not None and r["traced_bytes"] > 0
    assert "profiles in RAM: 2 people" in loaded().describe_ram()


def test_model_mismatch_is_skipped(disk):
    profiles.save_profile("old", profile_dict("old", unit(1, 0, 0), unit(1, .1, 0), source="other-model"))
    s = loaded()
    assert list(s.profiles) == ["alice", "bob"] and s.skipped == [("old", "other-model")]


def allowed(speaker, score, scores, threshold=0.5):
    return {"decision": "ALLOWED", "speaker": speaker, "score": score, "threshold": threshold,
            "scores": scores, "timing": {"process": 0.1}, "learn": None}


def scores_for(alice, bob=0.2):
    return {"alice": {"combined": alice}, "bob": {"combined": bob}}


def test_gates_pass_for_a_clear_match(disk):
    s = ProfileStore("test-model")  # the defaults: written to disk after every change
    s.load()
    r = allowed("alice", 0.95, scores_for(0.95))
    learning.maybe_learn(r, unit(1, .03, 0), s)
    assert r["learn"]["updated"] and r["learn"]["note"].startswith("updated (4 samples: 3 enrolled, 1 learned)")
    assert s.profiles["alice"].n == 4
    assert r["timing"]["learn"] >= 0 and r["timing"]["write"] > 0  # written to disk right away
    assert profiles.load_profile("alice")["n_samples"] == 4


def test_each_gate_can_refuse(disk):
    s = loaded()
    p = s.profiles["alice"]
    good_probe = unit(1, .03, 0)

    low = allowed("alice", 0.70, scores_for(0.70))  # above the accept threshold, below the learn floor
    learning.maybe_learn(low, good_probe, s)
    assert low["learn"]["note"] == "not updated (score 0.700 < 0.750 needed)"

    near_threshold = allowed("alice", 0.80, scores_for(0.80), threshold=0.70)  # < threshold + margin (0.85)
    learning.maybe_learn(near_threshold, good_probe, s)
    assert near_threshold["learn"]["note"].startswith("not updated (score 0.800 < 0.850")

    contested = allowed("alice", 0.90, scores_for(0.90, bob=0.85))  # bob nearly matches too
    learning.maybe_learn(contested, good_probe, s)
    assert contested["learn"]["note"].startswith("not updated (lead over bob 0.050 < 0.150")

    stranger = allowed("alice", 0.90, scores_for(0.90))  # scored well, but is far from the enrolled voice
    learning.maybe_learn(stranger, unit(0, 0, 1), s)
    assert stranger["learn"]["note"].startswith("not updated (similarity to enrolled voice")
    assert p.n == 3 and not any(r["learn"]["updated"] for r in (low, near_threshold, contested, stranger))


def test_not_allowed_clips_are_never_considered(disk):
    s = loaded()
    r = allowed("alice", 0.95, scores_for(0.95))
    r["decision"], r["speaker"] = "NOT ALLOWED", None
    learning.maybe_learn(r, unit(1, 0, 0), s)
    assert r["learn"] is None and s.profiles["alice"].n == 3


def test_a_run_of_near_misses_cannot_drag_the_profile_away(disk):
    """Each clip is a little further from the enrolled voice than the last; learning never moves the anchor."""
    s = loaded()
    p = s.profiles["alice"]
    anchor_before, _ = p.anchor()
    learned = 0
    for i in range(60):
        probe = unit(1, 0.0, 0.02 * (i + 1))  # slowly turning toward bob/carol's direction
        r = allowed("alice", 0.95, scores_for(0.95))
        learning.maybe_learn(r, probe, s)
        learned += r["learn"]["updated"]
    assert 0 < learned < 60  # the early, close ones were learned; once they were too far, none were
    assert np.allclose(p.anchor()[0], anchor_before)  # the enrolled voice never moved
    last = allowed("alice", 0.95, scores_for(0.95))
    learning.maybe_learn(last, unit(1, 0, 1.2), s)
    assert not last["learn"]["updated"]


def test_anchor_is_the_enrolled_takes_only(disk):
    s = loaded()
    p = s.profiles["alice"]
    anchor, floor = p.anchor()
    for _ in range(5):
        s.add_sample("alice", unit(0, 1, 0), 0.1)  # learned clips (however they got in)
    again, floor_again = p.anchor()
    assert np.allclose(anchor, again) and floor == pytest.approx(floor_again)
    assert 0.9 < floor <= 1.0


# ---------- CLI wiring ----------


def test_cli_aliases_and_exit_codes(monkeypatch):
    seen = {}
    monkeypatch.setattr(voice_id, "run_check", lambda a: seen.setdefault("args", a) and 42)
    monkeypatch.setattr(voice_id, "run_retrain", lambda a: 43)
    assert voice_id.main(["check", "--wav", "a.wav", "b.wav", "--json"]) == 42
    assert seen["args"].wav == ["a.wav", "b.wav"] and seen["args"].json
    assert voice_id.main(["test"]) == 42 and voice_id.main(["retrain"]) == 43 and voice_id.main(["tune"]) == 43


def test_cli_phrase_needs_transcript():
    with pytest.raises(SystemExit) as e:
        voice_id.main(["test", "--phrase", "hi", "--no-transcript"])
    assert e.value.code == 2


def test_cli_runtime_errors_exit_1(monkeypatch, capsys):
    def boom(_):
        raise RuntimeError("no microphone")
    monkeypatch.setattr(voice_id, "run_check", boom)
    assert voice_id.main(["test"]) == 1
    assert "error: no microphone" in capsys.readouterr().err


# ---------- settings that were asked for ----------


def test_security_settings():
    assert config.MAX_EXEMPLARS == 100  # 100 samples per person
    assert config.PROFILE_FLUSH_EVERY == 1  # a profile is written right after every change


def test_default_store_writes_every_change(disk, monkeypatch):
    writes = []
    real = store_mod.save_profile
    monkeypatch.setattr(store_mod, "save_profile", lambda person, d: (writes.append(person), real(person, d)))
    s = ProfileStore("test-model")  # defaults
    s.load()
    for i in range(3):
        s.add_sample("alice", unit(1, .01 * (i + 1), 0), 0.9)
        assert len(writes) == i + 1 and s.dirty == []  # on disk before the next clip is heard
    assert profiles.load_profile("alice") == s.profiles["alice"].to_dict()


def test_flush_is_atomic(disk, monkeypatch):
    s = loaded(flush_every=1)
    before = profiles.load_profile("alice")
    def die(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(profiles.shutil, "move", die)
    with pytest.raises(OSError):
        s.add_sample("alice", unit(1, .05, 0), 0.9)
    assert profiles.load_profile("alice") == before  # the old file is intact, no half-written one
    assert list(disk.glob(".voice_*.tmp")) == []


# ---------- vectorized maths == the slow loops ----------


def slow_calibrate(profs):
    """The original one-pair-at-a-time algorithm."""
    cos = scoring.cosine_similarity
    people = list(profs)
    genuine, impostor = [], []
    for person in people:
        ex = np.array(profs[person].vectors, dtype=np.float64)
        for i, probe in enumerate(ex):
            rest = np.delete(ex, i, axis=0)
            own = rest.mean(axis=0)
            own /= np.linalg.norm(own) + 1e-9
            genuine.append(scoring.combined_score(cos(probe, own), max(cos(probe, e) for e in rest)))
            for other in people:
                if other != person:
                    impostor.append(scoring.combined_score(
                        cos(probe, profs[other].centroid), max(cos(probe, e) for e in profs[other].vectors)))
    genuine, impostor = np.array(genuine), np.array(impostor)
    best = None
    for t in np.linspace(0, 1, 500):
        far, frr = np.mean(impostor >= t), np.mean(genuine < t)
        if best is None or abs(2.0 * far - frr) < best:
            best, threshold, eer = abs(2.0 * far - frr), float(t), float((far + frr) / 2)
    return threshold, eer


def random_people(n_people, n_samples, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(n_people):
        c = unit(*rng.normal(0, 1, 32))
        vs = [unit(*(c + rng.normal(0, .25, 32))) for _ in range(n_samples)]
        out[f"p{i}"] = make_profile(f"p{i}", *vs)
    return out


@pytest.mark.parametrize("n_people,n_samples", [(2, 3), (3, 12), (3, MAX_EXEMPLARS)])
def test_calibrate_threshold_matches_the_slow_loops(n_people, n_samples):
    profs = random_people(n_people, n_samples)
    assert scoring.calibrate_threshold(profs) == slow_calibrate(profs)


def test_scores_and_outliers_match_the_slow_loops():
    profs = random_people(2, 40, seed=5)
    probe = unit(*np.random.default_rng(9).normal(0, 1, 32))
    for person, got in scoring.score_against_profiles(probe, profs).items():
        p = profs[person]
        want_max = max(scoring.cosine_similarity(probe, e) for e in p.vectors)
        assert got["max_exemplar"] == pytest.approx(want_max, abs=1e-9)
        assert got["centroid"] == pytest.approx(scoring.cosine_similarity(probe, p.centroid), abs=1e-9)
    vs = [unit(1, 0, 0), unit(1, .02, 0), unit(1, 0, .02), unit(0, 0, 1), unit(0, .1, 1)]
    ex = [{"vector": v.tolist()} for v in vs]
    slow = [i for i in range(len(vs))
            if np.mean([scoring.cosine_similarity(vs[i], vs[j]) for j in range(len(vs)) if j != i])
            < config.OUTLIER_SIMILARITY_THRESHOLD]
    assert scoring.find_outlier_takes(ex) == slow == [3, 4]


# ---------- listening for speech (no microphone: a fake one feeds blocks) ----------


def feed_mic(monkeypatch, audio):
    """Make open_mic deliver `audio` (16 kHz) in MIC_BLOCK_SECONDS blocks, then keep silent."""
    class FakeMic:
        def __init__(self, on_audio):
            self.on_audio = on_audio
        def __enter__(self):
            step = int(config.MIC_BLOCK_SECONDS * SAMPLE_RATE)
            for i in range(0, len(audio), step):
                self.on_audio(audio[i:i + step])
            for _ in range(400):  # then 40 s of silence, so a wait can time out
                self.on_audio(np.zeros(step, np.float32))
            return self
        def __exit__(self, *a):
            pass
    monkeypatch.setattr(listen_mod, "open_mic", lambda on_audio, block_seconds=None: FakeMic(on_audio))
    monkeypatch.setattr(vad, "_loaded", True)
    monkeypatch.setattr(vad, "_silero_ready", False)  # the loudness detector: no sherpa needed


def quiet(seconds, seed=0):
    return np.random.default_rng(seed).normal(0, 0.0005, int(seconds * SAMPLE_RATE)).astype(np.float32)


def voice(seconds):
    """Continuous speech-like sound (no long gaps)."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.3 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def test_listen_keeps_the_lead_in_and_stops_at_the_end_of_speech(monkeypatch):
    feed_mic(monkeypatch, np.concatenate([quiet(5.0), voice(2.0), quiet(10.0, 1)]))
    clip = listen_mod.listen_for_speech()
    seconds = len(clip) / SAMPLE_RATE
    lead, tail, speech = config.VAD_SPEECH_LEAD, config.VAD_SPEECH_TAIL, 2.0
    assert speech + lead - 0.3 <= seconds <= speech + lead + tail + 0.3  # empty lead-in + speech + short tail
    assert np.abs(clip[: int(0.3 * SAMPLE_RATE)]).max() < 0.01  # the clip starts in the quiet before the word
    assert np.abs(clip[int((lead + 0.4) * SAMPLE_RATE): int((lead + 1.5) * SAMPLE_RATE)]).max() > 0.1


def test_listen_waits_without_growing_and_ignores_short_noises(monkeypatch):
    click = np.concatenate([quiet(3.0), voice(0.3), quiet(3.0, 2), voice(2.5), quiet(10.0, 3)])
    feed_mic(monkeypatch, click)
    clip = listen_mod.listen_for_speech(min_speech=config.LISTEN_MIN_SPEECH_SECONDS)
    assert len(clip) / SAMPLE_RATE > 2.5  # the 0.3 s click was dropped; the real speech was returned
    assert np.abs(clip).max() > 0.1 and len(clip) / SAMPLE_RATE < 5


def test_listen_gives_up_after_max_wait(monkeypatch):
    feed_mic(monkeypatch, quiet(30.0))
    assert listen_mod.listen_for_speech(max_wait=5.0) is None


def test_energy_vad_follows_loudness():
    v = vad.EnergyVad()
    for _ in range(10):
        v.accept_waveform(quiet(0.1))
    assert not v.is_speech_detected()
    v.accept_waveform(voice(0.1))
    assert v.is_speech_detected()


# ---------- test mode needs no keyboard ----------


def forbid_keyboard(monkeypatch):
    def nope(*a, **k):
        raise AssertionError("asked for keyboard input")
    monkeypatch.setattr("builtins.input", nope)


def test_check_listens_hands_free_and_writes_every_learned_clip(disk, monkeypatch, probe_is, capsys):
    forbid_keyboard(monkeypatch)
    probe_is(unit(1, .02, 0))
    s = ProfileStore("test-model")  # defaults: write on every change
    s.load()
    clips = iter([tone(seed=1), tone(seed=2)])
    def fake_listen(**kw):
        try:
            return next(clips)
        except StopIteration:
            raise KeyboardInterrupt  # the person presses Ctrl+C
    monkeypatch.setattr(check, "listen_for_speech", fake_listen)
    args = SimpleNamespace(json=True, verbose=False, wav=None, once=False, phrase=None)
    rc = check._check_clips(args, None, s, threshold=0.5, phrase=None, learn=True)
    out = capsys.readouterr()
    assert rc == 0 and "Stopped listening." in out.err
    results = [json.loads(l) for l in out.out.splitlines()]
    assert [r["decision"] for r in results] == ["ALLOWED", "ALLOWED"]
    assert s.ram_report()["disk_writes"] == 2  # one write per learned clip, as it happened
    assert profiles.load_profile("alice")["n_samples"] == 5


def test_check_once_stops_after_the_first_clip(disk, monkeypatch, probe_is):
    forbid_keyboard(monkeypatch)
    probe_is(unit(0, 0, 1))  # nobody we know
    monkeypatch.setattr(check, "listen_for_speech", lambda **kw: tone())
    s = ProfileStore("test-model")
    s.load()
    args = SimpleNamespace(json=False, verbose=False, wav=None, once=True)
    assert check._check_clips(args, None, s, 0.5, None, True) == 3  # NOT ALLOWED


# ---------- train --speak: nothing to press or type ----------


class FakeTTS:
    def __init__(self):
        self.said = []
    def say(self, text, speed=None):
        self.said.append(text)
    def say_pieces(self, texts, speed=None):  # joined clips: recorded as the one line they make
        self.said.append(" ".join(texts))
    def wait(self):
        pass
    def stop(self):
        pass
    def close(self):
        pass


def script_listen(monkeypatch, heard_lines):
    """What the person says, one answer per listen(): (audio, what Whisper heard)."""
    lines = iter(heard_lines)
    monkeypatch.setattr(guide, "listen", lambda: (tone(), next(lines)))


def test_spoken_name_and_yes_no_parsing():
    assert guide.spoken_name("My name is mary ann.") == "Mary Ann"
    assert guide.spoken_name("It's Bob") == "Bob"
    assert guide.spoken_name("  ") == "" and guide.spoken_name(None) == ""
    assert guide.heard_yes_no("Yes, that's right.") is True
    assert guide.heard_yes_no("no") is False
    assert guide.heard_yes_no("yes no") is None and guide.heard_yes_no("banana") is None
    assert guide.heard_yes_no("Yes, that is right.") is True and guide.heard_yes_no("No, that is wrong.") is False
    assert guide.heard_yes_no("that is not right") is None  # "not right" must never be read as a yes
    assert guide.heard_yes_no("No, that is not right.") is None  # mixed words: unclear, so it asks again
    assert guide.heard_yes_no("Yes, replace it.") is True and guide.heard_yes_no("No, keep it.") is False


def hands_free_train(monkeypatch, disk, heard_lines, name=None):
    import train
    forbid_keyboard(monkeypatch)
    fake_tts = FakeTTS()
    monkeypatch.setattr(train, "ensure_npu_model", lambda backend: None)
    monkeypatch.setattr(train.stt, "load", lambda m: setattr(stt, "_current", FakeSTT("")))
    monkeypatch.setattr(train.tts, "load", lambda: setattr(tts, "_current", fake_tts))
    monkeypatch.setattr(train.vad, "load", lambda: None)
    monkeypatch.setattr(train, "load_model", lambda backend: SimpleNamespace(source="test-model"))
    counter = iter(range(1000))
    monkeypatch.setattr(train, "get_embedding", lambda m, a: unit(1, 0.01 * next(counter), 0))
    monkeypatch.setattr(train, "capture_take", lambda *a, **k: tone())
    script_listen(monkeypatch, heard_lines)
    monkeypatch.setattr(tts, "_current", fake_tts)
    args = SimpleNamespace(speak=True, name=name, backend="cpu", stt_model="tiny.en")
    return train.run_train(args), fake_tts


def test_train_speak_asks_the_name_by_voice(disk, monkeypatch):
    rc, voice_out = hands_free_train(monkeypatch, disk, ["my name is erin", "yes that is right"])
    assert rc == 0
    saved = profiles.load_profile("Erin")
    assert saved["n_samples"] == len(phrases.ENROLL_TAKES) and saved["model_source"] == "test-model"
    said = " ".join(voice_out.said)
    assert "Please say: my name is" in said and "I heard Erin" in said and "All done" in said


def test_train_speak_name_not_confirmed_then_corrected(disk, monkeypatch):
    rc, _ = hands_free_train(monkeypatch, disk, ["Aaron", "no", "Erin", "yeah"])
    assert rc == 0 and profiles.load_profile("Erin") is not None and profiles.load_profile("Aaron") is None


def test_train_speak_gives_up_cleanly_when_no_name_is_understood(disk, monkeypatch):
    with pytest.raises(ValueError, match="--name"):
        hands_free_train(monkeypatch, disk, ["", "", ""])


def test_train_speak_overwrite_is_asked_aloud(disk, monkeypatch):
    before = profiles.load_profile("alice")
    rc, voice_out = hands_free_train(monkeypatch, disk, ["no"], name="alice")  # "replace?" -> no
    assert rc == 0 and profiles.load_profile("alice") == before  # untouched
    assert any("already have a voice for" in t for t in voice_out.said) and any("cancelled" in t for t in voice_out.said)
    rc, _ = hands_free_train(monkeypatch, disk, ["yes"], name="alice")  # -> yes
    assert rc == 0 and profiles.load_profile("alice")["n_samples"] == len(phrases.ENROLL_TAKES)


# ---------- downloads can't leave a half-finished model folder ----------


def make_archive(path):
    import io
    import tarfile
    with tarfile.open(path, "w:bz2") as tar:
        for name, data in (("model/tokens.txt", b"a b c"), ("model/model.int8.onnx", b"x" * 100),
                           ("model/skip.me", b"no")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_fetch_archive_keeps_only_what_is_wanted(tmp_path, monkeypatch):
    src = tmp_path / "src.tar.bz2"
    make_archive(src)
    monkeypatch.setattr(fetch, "download", lambda urls, dest, **k: dest.write_bytes(src.read_bytes()))
    folder = tmp_path / "models" / "whisper"
    fetch.fetch_archive("http://x", folder, keep=lambda n: n != "skip.me")
    assert sorted(p.name for p in folder.iterdir()) == ["model.int8.onnx", "tokens.txt"]
    assert not (tmp_path / "models" / "whisper.partial").exists()


def test_an_interrupted_download_leaves_nothing_that_looks_finished(tmp_path, monkeypatch):
    src = tmp_path / "src.tar.bz2"
    make_archive(src)
    monkeypatch.setattr(fetch, "download", lambda urls, dest, **k: dest.write_bytes(src.read_bytes()))
    folder = tmp_path / "models" / "whisper"
    calls = []
    def keep(name):
        calls.append(name)
        if len(calls) == 2:
            raise KeyboardInterrupt  # power cut / Ctrl+C half way through unpacking
        return True
    with pytest.raises(KeyboardInterrupt):
        fetch.fetch_archive("http://x", folder, keep=keep)
    assert not folder.exists() and not (tmp_path / "models" / "whisper.partial").exists()
    fetch.fetch_archive("http://x", folder, keep=lambda n: True)  # the retry starts clean and completes
    assert (folder / "tokens.txt").read_bytes() == b"a b c"


def test_a_failed_download_cleans_up(tmp_path, monkeypatch):
    def fail(urls, dest, **k):
        raise RuntimeError("no network")
    monkeypatch.setattr(fetch, "download", fail)
    folder = tmp_path / "models" / "piper"
    with pytest.raises(RuntimeError, match="no network"):
        fetch.fetch_archive("http://x", folder, keep=lambda n: True)
    assert not folder.exists() and not (tmp_path / "models" / "piper.partial").exists()


# ---------- a voice that loads but can't speak is reported, not silent ----------


class SilentEngine:
    def generate(self, text, sid=0, speed=1.0):
        return SimpleNamespace(samples=[], sample_rate=0)


class ChattyEngine:
    def generate(self, text, sid=0, speed=1.0):
        return SimpleNamespace(samples=[0.1, 0.2], sample_rate=16000)


def test_a_silent_voice_is_detected():
    with pytest.raises(RuntimeError, match="no audio"):
        tts.TextToSpeech(SilentEngine()).check()
    with pytest.raises(RuntimeError, match="no audio"):
        tts.TextToSpeech(SilentEngine()).say("hello")  # clear message, not a cryptic sound-card error
    tts.TextToSpeech(ChattyEngine()).check()  # a working voice passes


# ---------- Whisper's repetition loop ----------


def test_collapse_repeats():
    c = stt.collapse_repeats
    assert c("Open Sesame Open Sesame Open Sesame Open Sesame") == "Open Sesame"
    assert c("Open Sesame " * 6 + "Open S") == "Open Sesame"  # the last word cut off mid-way
    assert c("Open sesame, open sesame, open sesame.") == "Open sesame,"
    assert c("Open sesame open sesame") == "Open sesame open sesame"  # a person saying it twice: kept
    assert c("Open the front door.") == "Open the front door."
    assert c("no no no way") == "no no no way" and c("") == ""
    assert scoring.phrase_similarity("open sesame", c("Open Sesame " * 7)) == 1.0  # now the phrase check passes


def test_out_prints_stamped_lines_on_stdout_and_keeps_blank_lines(capsys):
    timing.out("first")
    timing.out("\nsecond\n")
    timing.out()
    out = capsys.readouterr()
    assert out.err == ""
    lines = out.out.split("\n")
    assert re.fullmatch(r"\d\d:\d\d:\d\d\.\d{3} \+ *\d+\.\d{3}s  first", lines[0])
    assert lines[1] == "" and lines[2].endswith("second") and lines[3] == "" and lines[4] == ""


# ---------- test without --phrase: the voice alone decides, and the verdict is spoken ----------


@pytest.mark.parametrize("said", ["open sesame", "banana banana banana", ""])
def test_no_phrase_decision_ignores_what_was_said(two_people, probe_is, said):
    probe_is(unit(1, .02, 0))
    r = decide(two_people, text=said)
    assert (r["decision"], r["speaker"], r["phrase"]) == ("ALLOWED", "alice", None)
    probe_is(unit(0, 0, 1))
    r = decide(two_people, text=said)
    assert (r["decision"], r["reason"]) == ("NOT ALLOWED", "speaker not recognized")


def test_speech_to_text_always_loads_unless_no_transcript(monkeypatch):
    loaded = []
    monkeypatch.setattr(check.stt, "load", lambda m: loaded.append(m))
    monkeypatch.setattr(check, "ensure_npu_model", lambda b: None)
    monkeypatch.setattr(check.vad, "load", lambda: None)

    def stop(*a, **k):
        raise RuntimeError("stop here")  # past the speech-model step: that is all we look at
    monkeypatch.setattr(check, "load_model", stop)
    base = dict(phrase=None, no_transcript=False, speak=False, wav=None,
                backend="cpu", stt_model="tiny.en")
    for extra, expect in (({}, ["tiny.en"]), ({"phrase": "hi"}, ["tiny.en"]),
                          ({"no_transcript": True}, [])):
        loaded.clear()
        with pytest.raises(RuntimeError):
            check.run_check(SimpleNamespace(**{**base, **extra}))
        assert loaded == expect


def test_no_phrase_still_reports_what_was_said(two_people, probe_is):
    probe_is(unit(1, .02, 0))
    r = decide(two_people, text="banana banana")
    assert r["decision"] == "ALLOWED" and r["text"] == "banana banana" and r["phrase"] is None


def test_phrase_run_speaks_both_verdicts(disk, monkeypatch, probe_is, capsys):
    forbid_keyboard(monkeypatch)
    spoken = []
    monkeypatch.setattr(check.tts, "say", spoken.append)
    monkeypatch.setattr(check.tts, "say_allowed", lambda person: spoken.append(phrases.SAY["allowed"].format(name=person)))
    monkeypatch.setattr(check.tts, "available", lambda: True)
    monkeypatch.setattr(check, "listen_for_speech", lambda **kw: tone())
    s = ProfileStore("test-model")
    s.load()
    args = SimpleNamespace(json=True, verbose=False, wav=None, once=True, phrase="cooler beans")
    probe_is(unit(1, .02, 0))
    stt._current = FakeSTT("Cooler beans")
    assert check._check_clips(args, None, s, 0.5, "cooler beans", False) == 0
    stt._current = FakeSTT("open the garage door")
    assert check._check_clips(args, None, s, 0.5, "cooler beans", False) == 3
    # only the verdicts are spoken: the secret phrase is never prompted, spoken or printed
    assert spoken == [phrases.SAY["listening"], phrases.SAY["allowed"].format(name="alice"),
                      phrases.SAY["listening"], phrases.SAY["not_allowed"]]
    out = capsys.readouterr()
    assert "Please say" not in out.out + out.err  # no prompt is printed either
    assert all("expected" not in json.loads(l)["phrase"] for l in out.out.splitlines())


def test_verdict_is_spoken_both_ways(disk, monkeypatch, probe_is):
    forbid_keyboard(monkeypatch)
    spoken = []
    monkeypatch.setattr(check.tts, "say", spoken.append)
    monkeypatch.setattr(check.tts, "say_allowed", lambda person: spoken.append(phrases.SAY["allowed"].format(name=person)))
    monkeypatch.setattr(check.tts, "available", lambda: True)
    monkeypatch.setattr(check, "listen_for_speech", lambda **kw: tone())
    s = ProfileStore("test-model")
    s.load()
    args = SimpleNamespace(json=True, verbose=False, wav=None, once=True, phrase=None)
    probe_is(unit(1, .02, 0))
    assert check._check_clips(args, None, s, 0.5, None, False) == 0
    probe_is(unit(0, 0, 1))
    assert check._check_clips(args, None, s, 0.5, None, False) == 3
    # a spoken "I'm listening." before every listen, then the verdict
    assert spoken == [phrases.SAY["listening"], phrases.SAY["allowed"].format(name="alice"),
                      phrases.SAY["listening"], phrases.SAY["not_allowed"]]


def test_cli_test_defaults_speak_on_and_no_speak_turns_it_off(monkeypatch):
    seen = []
    monkeypatch.setattr(voice_id, "run_check", lambda a: seen.append(a) or 0)
    voice_id.main(["test"]); voice_id.main(["test", "--no-speak"])
    assert seen[0].speak is True and seen[0].phrase is None and seen[0].no_transcript is False
    assert seen[1].speak is False


# --- speaker output: pick a rate the sound card accepts, resample to it ---


def test_resample_keeps_tone_and_length():
    import audio

    t = np.arange(16000) / 16000
    tone = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    up = audio.resample(tone, 16000, 48000)
    assert len(up) == 48000
    assert int(np.argmax(np.abs(np.fft.rfft(up)))) == 440
    assert audio.resample(tone, 16000, 16000) is not None


def test_play_resamples_to_a_rate_the_card_accepts(monkeypatch):
    import audio

    played = {}

    class FakeSD:
        def query_devices(self, kind=None):
            return {"default_samplerate": 44100.0}

        def check_output_settings(self, samplerate, channels, dtype):
            if samplerate != 48000:
                raise Exception("paInvalidSampleRate")

        def play(self, data, rate):
            played["shape"], played["rate"] = data.shape, rate

    monkeypatch.setattr(audio, "_sd", FakeSD())
    monkeypatch.setattr(audio, "_output_settings", {})
    audio.play(np.zeros(16000, dtype=np.float32), 16000)
    assert played["rate"] == 48000 and played["shape"] == (48000,)


def test_stt_auto_falls_back_to_whisper_without_npu_model():
    import stt

    assert stt.resolve_model("tiny.en") == "tiny.en"
    assert stt.resolve_model("auto") in ("tiny.en", "citrinet-512")


# --- NPU diagnostics and the Citrinet graph rewrite ---


def test_npu_log_summary():
    from npu_info import summarize

    log = (
        "W SupportedOp] Fallback unsupported op (node_unit) Where  to cpu.\n"
        "W SupportedOp] Fallback unsupported op (node_unit) Where  to cpu.\n"
        "W SupportedOp] Fallback unsupported op (node_unit) ReduceSum  to cpu.\n"
        "W GetCapability] VSINPUExecutionProvider::GetCapability, number of partitions supported by "
        "VSINPU: 47; number of nodes in the graph: 1807; number of nodes supported by VSINPU: 1760\n"
    )
    text = summarize(log)
    assert "1760 of 1807 nodes on the NPU, in 47 pieces" in text and "Where x2" in text and "ReduceSum x1" in text
    assert summarize("nothing about the npu") is None


def test_ctc_graph_rewrites_masked_mean_and_drops_logsoftmax():
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    import ctc_graph

    T = 8
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, T])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4, 1])
    inits = [
        numpy_helper.from_array(np.zeros((1, 1, T), dtype=bool), "is_padding"),  # nothing is padding
        numpy_helper.from_array(np.array(-1, dtype=np.int64).reshape(1), "axes"),
        numpy_helper.from_array(np.array(float(T), dtype=np.float32), "count"),
    ]
    nodes = [
        helper.make_node("Constant", [], ["zero"], value=numpy_helper.from_array(np.array(0.0, dtype=np.float32))),
        helper.make_node("Where", ["is_padding", "zero", "x"], ["masked"], name="Where_1"),
        helper.make_node("ReduceSum", ["masked", "axes"], ["total"], keepdims=1, name="ReduceSum"),
        helper.make_node("Div", ["total", "count"], ["mean"], name="Div"),
        helper.make_node("Mul", ["masked", "masked"], ["sq"], name="Mul_1"),  # the other reader of the masked x
        helper.make_node("ReduceMean", ["sq"], ["sqmean"], axes=[-1], keepdims=1, name="rm"),
        helper.make_node("Add", ["mean", "sqmean"], ["sum"], name="Add"),
        helper.make_node("LogSoftmax", ["sum"], ["out"], axis=1, name="LogSoftmax"),
    ]
    model = helper.make_model(helper.make_graph(nodes, "g", [x], [out], inits),
                              opset_imports=[helper.make_opsetid("", 16)])
    model.ir_version = 8
    data = np.random.default_rng(1).normal(size=(1, 4, T)).astype(np.float32)
    expected = data.mean(-1, keepdims=True) + (data**2).mean(-1, keepdims=True)

    stats = ctc_graph.simplify(model)
    ops = {n.op_type for n in model.graph.node}
    assert stats["pools"] == 1 and stats["logsoftmax"]
    assert not ops & {"Where", "ReduceSum", "Div", "LogSoftmax"} and "GlobalAveragePool" in ops
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    got = session.run(None, {"x": data})[0]
    assert np.allclose(got, expected, atol=1e-5)  # ends on the raw scores, no LogSoftmax


def test_stt_default_is_whisper_and_ctc_cpu_switch():
    import config

    assert config.STT_MODEL == "tiny.en"  # Citrinet on the NPU is opt-in (long compile)


# ---------- every spoken line is cached; only changed or new lines are rendered ----------


class CountingEngine:
    def __init__(self):
        self.calls = []

    def generate(self, text, sid=0, speed=1.0):
        self.calls.append(text)
        return SimpleNamespace(samples=[0.1] * 100, sample_rate=22050)


def test_precache_renders_once_then_only_what_changed(tmp_path, monkeypatch):
    import phrases
    monkeypatch.setattr(tts, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(tts, "enrolled", lambda: ["Mary_Ann", "bob"])
    engine = CountingEngine()
    voice = tts.TextToSpeech(engine)
    first = tts.precache(voice=voice)
    assert first == len(set(tts.expected_lines())) and first > 0
    assert "Access granted. Welcome," in engine.calls and "Mary Ann." in engine.calls and "Not allowed." in engine.calls
    assert "Allowed. Welcome, Mary Ann." not in engine.calls  # the welcome is made of pieces now
    engine.calls.clear()
    assert tts.precache(voice=voice) == 0 and engine.calls == []  # everything matches: nothing made
    monkeypatch.setitem(phrases.SAY, "allowed", "Hello {name}, come in.")  # the owner rewords it
    tts.precache(voice=voice)
    assert sorted(engine.calls) == ["Mary Ann,", "bob,", "come in."]  # "Hello" is already a clip of the welcome
    engine.calls.clear()
    monkeypatch.setattr(tts, "enrolled", lambda: ["Mary_Ann", "bob", "Zed"])  # someone is added
    tts.precache(voice=voice)
    # only their name (once as "Zed," in the welcome, once as "Zed." for the questions); every fixed part is there
    assert sorted(engine.calls) == ["Zed,", "Zed."]


def test_new_person_only_renders_their_name(tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(tts, "enrolled", lambda: ["alice"])
    engine = CountingEngine()
    voice = tts.TextToSpeech(engine)
    tts.precache(voice=voice)
    engine.calls.clear()
    tts.precache(tts.verdict_lines(["Mary_Ann"]), voice=voice)  # what train.py does after enrolling
    assert engine.calls == ["Mary Ann."]
    engine.calls.clear()
    tts.precache(tts.verdict_lines(["Mary_Ann"]), voice=voice)  # a name done once is never made again
    assert engine.calls == []


def test_allowed_pieces_follow_the_wording(monkeypatch):
    import phrases
    assert tts.allowed_pieces("Mary_Ann") == ["Access granted. Welcome,", "Mary Ann."]
    monkeypatch.setitem(phrases.SAY, "allowed", "Hello {name}, come in.")
    assert tts.allowed_pieces("bob") == ["Hello", "bob,", "come in."]
    monkeypatch.setitem(phrases.SAY, "allowed", "Access granted.")  # no name in the wording at all
    assert tts.allowed_pieces("bob") == ["Access granted."] and tts.lead_lines() == ["Access granted."]


def test_join_clips_puts_a_gap_between_and_matches_rates():
    a, b = np.ones(100, dtype=np.float32), np.full(50, 0.5, dtype=np.float32)
    joined, rate = tts.join_clips([(a, 22050), (b, 22050)], gap=0.01)
    assert rate == 22050 and len(joined) == 100 + int(22050 * 0.01) + 50
    assert joined[:100].min() == 1 and joined[100] == 0 and joined[-1] == 0.5
    mixed, _ = tts.join_clips([(a, 22050), (np.ones(11025, dtype=np.float32), 11025)], gap=0)
    assert len(mixed) == 100 + 22050  # a clip at another rate is stretched to the first one's


def test_say_allowed_plays_one_buffer_from_cached_clips(tmp_path, monkeypatch):
    import audio
    monkeypatch.setattr(tts, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(tts, "enrolled", lambda: ["Mary_Ann"])
    engine = CountingEngine()
    monkeypatch.setattr(tts, "_current", tts.TextToSpeech(engine))
    tts.precache()
    engine.calls.clear()
    played = []
    monkeypatch.setattr(audio, "play", lambda samples, rate: played.append((len(samples), rate)))
    monkeypatch.setattr(audio, "get_sd", lambda: SimpleNamespace(wait=lambda: None))
    tts.say_allowed("Mary_Ann")
    assert engine.calls == [] and len(played) == 1  # all from the cache, one play call
    assert played[0][0] == 100 + int(22050 * tts.TTS_JOIN_GAP) + 100
    tts.say_allowed("brand_new")  # not rendered yet: only the name is made, then it still speaks
    assert engine.calls == ["brand new."] and len(played) == 2


def test_cached_lines_never_load_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "CACHE_DIR", tmp_path / "cache")
    tts.precache(["Not allowed."], voice=tts.TextToSpeech(CountingEngine()))
    def boom():
        raise AssertionError("the model must not load for a cached line")
    voice = tts.TextToSpeech(factory=boom)
    samples, rate = voice.synthesize("Not allowed.")
    assert rate == 22050 and len(samples) == 100


# ---------- spoken lines: combined clips, no one-word sentences, the listening cue ----------


def test_no_spoken_line_has_a_one_word_sentence():
    """A lone word ("Allowed.", "Good.") is rendered as a clipped blip: every sentence needs 2+ words."""
    lines = list(phrases.SAY.values()) + [h[1] for h in phrases.VOLUME_HINTS.values()]
    for line in lines:
        for sentence in re.split(r"(?<=[.?!])\s+", line.strip()):
            body = re.sub(r"\{\w+\}", "x y", sentence)  # a filled-in name or sentence is not one word
            assert len(re.findall(r"[A-Za-z']+", body)) >= 2, f"one-word sentence {sentence!r} in {line!r}"


def test_template_pieces_join_fixed_parts_and_values():
    say = phrases.SAY
    assert tts.template_pieces(say["welcome"], name="Mary Ann", total="five")[:2] == ["Hello", "Mary Ann."]
    assert tts.template_pieces(say["confirm_name"], name="Brendan")[:2] == ["I heard", "Brendan."]
    assert tts.template_pieces(say["please_say"], phrase="Take the bus.") == ["Please say:", "Take the bus."]
    assert tts.template_pieces(say["retry"], advice="That was quiet.", phrase="Go on.") == \
        ["That was quiet.", "Let's try again. Please say:", "Go on."]
    assert tts.template_pieces("Just words.") == ["Just words."]
    # without values only the fixed parts are real clips: that is what gets cached ahead of time
    assert tts.fixed_pieces(say["confirm_name"]) == ["I heard", "Is that right? Please say: yes, that is right. Or say: no, that is wrong."]


def test_first_run_has_the_enrollment_lines_cached_ahead(tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(tts, "enrolled", lambda: [])
    engine = CountingEngine()
    tts.precache(voice=tts.TextToSpeech(engine))
    for phrase, _ in phrases.ENROLL_TAKES:
        assert phrase in engine.calls  # each sentence the person reads is its own clip, made before train
    assert "Please say:" in engine.calls and "Hello" in engine.calls and "I heard" in engine.calls
    engine.calls.clear()
    tts.precache(["Brendan."], voice=tts.TextToSpeech(engine))  # a new name: one short clip, nothing else
    assert engine.calls == ["Brendan."]


def test_guide_speaks_names_and_sentences_as_joined_clips(monkeypatch):
    said, pieces = [], []
    monkeypatch.setattr(guide.tts, "available", lambda: True)
    monkeypatch.setattr(guide.tts, "say", said.append)
    monkeypatch.setattr(guide.tts, "say_pieces", pieces.append)
    guide.guide_say_key("welcome", name="Brendan", total="five")
    assert said == [] and pieces[0][:2] == ["Hello", "Brendan."]  # never one never-seen whole string
    monkeypatch.setattr(guide, "listen", lambda: (None, "yes that is right"))
    monkeypatch.setattr(guide, "ask_yes_no", lambda q, attempts=3, pieces=None: True)
    monkeypatch.setattr(guide, "spoken_name", lambda heard: "Brendan")
    pieces.clear()
    assert guide.ask_name() == "Brendan"
    assert any("Brendan." in p for p in pieces)  # the name is said back once it is confirmed
