"""
How `check` (test mode) reports one clip: only the values it needed and the values it got.

A result is a plain dict (see check.evaluate_clip). It prints two ways:

  text (default)   one short block, same lines in the same order every time:

      time:         12:03:44.912 (clip 3.4 s)
      quality:      OK (rms 0.041 >= 0.003, snr 24.1 dB >= 8.0)
      speaker:      alice
      similarity:   0.768 >= 0.480 PASS   (centroid 0.712, best take 0.801)
      confidence:   93.2%
      text:         "open sesame"
      phrase:       0.95 >= 0.75 MATCH
      profile:      not updated (score 0.768 < 0.750 needed)
      timing:       listened 6.20 s, embed 412 ms, transcribe 1.84 s, total 2.29 s
      decision:     ALLOWED (alice)

  json (--json)    the same values as one JSON object per line, for scripts and tests.

`time` is when the clip was decided; `timing` is how long each part took ("listened" is the
wait for speech plus the speech itself; "total" is clip in -> decision and learning done).
Lines that don't apply are left out (no confidence with one enrolled person, no phrase line
without --phrase, no text with --no-transcript, no profile line unless the clip was allowed
and learning is on).
"""

import json

from timing import fmt_duration

_TIMING_ORDER = (
    ("listened", "listened"), ("quality", "quality"), ("embed", "embed"), ("score", "score"),
    ("transcribe", "transcribe"), ("learn", "learn"), ("write", "write"), ("process", "total"),
)


def _timing_line(timing):
    """'embed 412 ms, transcribe 1.84 s, total 2.29 s': the parts that ran, in order."""
    return ", ".join(
        f"{label} {fmt_duration(timing[key])}" for key, label in _TIMING_ORDER if timing.get(key) is not None
    )


def _verdict(ok):
    return "PASS" if ok else "FAIL"


def format_result(r, verbose=False):
    """The text block for one result dict."""
    q = r["quality"]
    lines = [f"time:         {r['time']} (clip {r['clip_seconds']:.1f} s)"]

    if q["issues"]:
        lines.append(f"quality:      FAIL ({'; '.join(q['issues'])})")
        lines.append(f"timing:       {_timing_line(r['timing'])}")
        lines.append("decision:     RETRY (clip rejected, please record again)")
        return "\n".join(lines)

    lines.append(
        f"quality:      OK (rms {q['rms']:.3f} >= {q['min_rms']:.3f}, "
        f"snr {q['snr_db']:.1f} dB >= {q['min_snr_db']:.1f})"
    )

    if r["speaker"] is not None:
        lines.append(f"speaker:      {r['speaker']}")
    else:
        lines.append(f"speaker:      none (closest: {r['closest']})")

    cmp_ = ">=" if r["score"] >= r["threshold"] else "<"
    lines.append(
        f"similarity:   {r['score']:.3f} {cmp_} {r['threshold']:.3f} {_verdict(r['speaker'] is not None)}"
        f"   (centroid {r['centroid']:.3f}, best take {r['max_exemplar']:.3f})"
    )

    if r["confidence"] is not None:
        lines.append(f"confidence:   {r['confidence']:.1f}%")

    if r["text"] is not None:
        lines.append(f'text:         "{r["text"]}"' if r["text"] else "text:         (no speech recognized)")

    p = r["phrase"]
    if p is not None:
        if p["similarity"] is None:
            lines.append("phrase:       could not be verified (no transcript)")
        else:
            cmp_ = ">=" if p["similarity"] >= p["needed"] else "<"
            word = "MATCH" if p["match"] else "MISMATCH"
            lines.append(f"phrase:       {p['similarity']:.2f} {cmp_} {p['needed']:.2f} {word}")

    if r["learn"] is not None:
        lines.append(f"profile:      {r['learn']['note']}")

    lines.append(f"timing:       {_timing_line(r['timing'])}")

    if r["decision"] == "ALLOWED":
        lines.append(f"decision:     ALLOWED ({r['speaker']})")
    else:
        lines.append(f"decision:     NOT ALLOWED ({r['reason']})")

    if verbose:
        learn = r["learn"]
        if learn is not None:
            lines.append("")
            lines.append("learning gates (value / needed):")
            lines.append(f"  score:               {learn['score']:.3f} / {learn['score_needed']:.3f}")
            if learn["lead"] is not None:
                lines.append(f"  lead over runner-up: {learn['lead']:.3f} / {learn['lead_needed']:.3f}")
            if learn["enrolled_similarity"] is not None:
                lines.append(
                    f"  enrolled voice:      {learn['enrolled_similarity']:.3f} / {learn['enrolled_needed']:.3f}"
                )
        lines.append("")
        lines.append("per-person scores (centroid / best take / combined):")
        for name, s in sorted(r["scores"].items(), key=lambda kv: -kv[1]["combined"]):
            lines.append(f"  {name}: {s['centroid']:.3f} / {s['max_exemplar']:.3f} / {s['combined']:.3f}")
    return "\n".join(lines)


def _round(value):
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_round(v) for v in value]
    return value


def format_json(r):
    """One line of JSON for one result dict (floats rounded to 4 places)."""
    return json.dumps(_round(r), sort_keys=False)
