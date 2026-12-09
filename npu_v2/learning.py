"""
Learning: may this clip change the speaker's profile?

Only a clip that was ALLOWED is even considered, and then it must pass every gate, in this
order (the first one that fails is the reason that is reported):

  1 score       the clip's score is at least MIN_COMBINED_SCORE_TO_LEARN and at least
                LEARN_MARGIN_OVER_THRESHOLD above the accept threshold
  2 lead        with more than one person enrolled, the winner beats the runner-up by at least
                LEARN_MIN_LEAD_OVER_RUNNER_UP (a clip that two people nearly match is not
                evidence about either)
  3 enrolled    the clip is close to the ENROLLED voice (the takes made by `train`; learning
                never moves it, so a run of near-misses can't drag the profile away): at least
                UPDATE_SIMILARITY_THRESHOLD, and not more than LEARN_ANCHOR_SLACK worse than the
                person's own enrolled takes are against it
  4 room        the profile has a free slot or a learned clip to replace (enrolled takes are
                never replaced, see PROTECT_ENROLLED_TAKES)

evaluate_gates() is the pure check; maybe_learn() applies it and updates the store. Both report
every value and every requirement so a test run shows exactly why a clip did or didn't count.
"""

import time

from config import (
    LEARN_ANCHOR_SLACK,
    LEARN_MARGIN_OVER_THRESHOLD,
    LEARN_MIN_LEAD_OVER_RUNNER_UP,
    MIN_COMBINED_SCORE_TO_LEARN,
    UPDATE_SIMILARITY_THRESHOLD,
)
from scoring import cosine_similarity


def evaluate_gates(score, threshold, scores, person, probe, profile):
    """
    Check all the gates for a clip that `person` was allowed in with.

    scores is {person: {"combined", ...}} for everyone enrolled; probe is the clip's embedding;
    profile is `person`'s RAM profile. Returns (ok, note, details): details always has every
    value and requirement that could be computed, note says why not (or that it passed).
    """
    runner_up = max((p for p in scores if p != person), key=lambda p: scores[p]["combined"], default=None)
    details = {
        "score": score,
        "score_needed": max(MIN_COMBINED_SCORE_TO_LEARN, threshold + LEARN_MARGIN_OVER_THRESHOLD),
        "lead": None if runner_up is None else score - scores[runner_up]["combined"],
        "lead_needed": None if runner_up is None else LEARN_MIN_LEAD_OVER_RUNNER_UP,
        "enrolled_similarity": None,
        "enrolled_needed": None,
    }

    if score < details["score_needed"]:
        return False, f"score {score:.3f} < {details['score_needed']:.3f} needed", details

    if runner_up is not None and details["lead"] < details["lead_needed"]:
        return False, (
            f"lead over {runner_up} {details['lead']:.3f} < {details['lead_needed']:.3f} needed"
        ), details

    anchor, own_floor = profile.anchor()
    details["enrolled_similarity"] = cosine_similarity(probe, anchor)
    details["enrolled_needed"] = max(UPDATE_SIMILARITY_THRESHOLD, own_floor - LEARN_ANCHOR_SLACK)
    if details["enrolled_similarity"] < details["enrolled_needed"]:
        return False, (
            f"similarity to enrolled voice {details['enrolled_similarity']:.3f} "
            f"< {details['enrolled_needed']:.3f} needed"
        ), details

    if not profile.can_learn():
        return False, "no learned clip to replace (the profile is full of enrolled takes)", details

    return True, "passed every gate", details


def maybe_learn(result, probe, store):
    """
    Fold an allowed clip into the person's profile if it passes the gates.

    Sets result["learn"] to {"updated", "note", ...every gate value and requirement}, and adds
    "learn" (and, when the profile was written, "write") seconds to result["timing"]. Does
    nothing, leaving result["learn"] None, for a clip that wasn't allowed.

    The profile changes in RAM first, then is written to disk right away (the store's flush
    policy), so a crash between clips loses nothing.
    """
    if result["decision"] != "ALLOWED":
        return
    person = result["speaker"]
    profile = store.profiles[person]
    started = time.perf_counter()

    ok, reason, details = evaluate_gates(
        result["score"], result["threshold"], result["scores"], person, probe, profile
    )
    if ok:
        writes_before = store.disk_writes
        if store.add_sample(person, probe, cosine_similarity(probe, profile.centroid)):
            note = (
                f"updated ({profile.n} samples: {profile.n_enrolled} enrolled, "
                f"{profile.n_learned} learned)"
            )
            if store.disk_writes > writes_before:
                result["timing"]["write"] = store.last_flush_seconds
        else:  # (can't happen after the room gate; kept so a store refusal is never silent)
            ok, reason = False, "the profile has no room for it"
    if not ok:
        note = f"not updated ({reason})"

    elapsed = time.perf_counter() - started
    result["timing"]["learn"] = elapsed - (result["timing"].get("write") or 0.0)
    result["timing"]["process"] += elapsed
    result["learn"] = {"updated": ok, "note": note, **details}
