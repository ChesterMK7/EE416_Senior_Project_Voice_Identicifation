"""
Scoring: pure maths, no audio and no files. Everything `check` decides is computed here.

cosine_similarity / combined_score    how alike two voices are
score_against_profiles                a clip's scores against every enrolled person
pick_speaker                          closest person, confidence %, and who (if anyone) passes
calibrate_threshold                   the accept threshold, from the enrollment data alone
find_outlier_takes                    enrollment takes that sound unlike the rest
phrase_similarity                     did they say the right words
"""

import difflib
import re

import numpy as np

from config import (
    CENTROID_WEIGHT,
    FALLBACK_THRESHOLD,
    MAX_EXEMPLAR_WEIGHT,
    OUTLIER_SIMILARITY_THRESHOLD,
    TEMPERATURE,
)


def cosine_similarity(a, b):
    """Cosine similarity between two vectors, in [-1, 1] (computed in float64)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def cosine_matrix(a, b):
    """
    Cosine similarity between every row of `a` (n, d) and every row of `b` (m, d) -> (n, m).
    The same formula as cosine_similarity, for many pairs at once (profiles hold up to 100
    samples each, so one-pair-at-a-time loops get slow on a small board).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    norms = np.outer(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
    return (a @ b.T) / (norms + 1e-9)


def exemplar_vectors(profile):
    """A profile's exemplar vectors as an (n, d) array (a view into its RAM block, no copy)."""
    return profile.vectors


def combined_score(centroid_sim, max_exemplar_sim):
    """Weighted blend of centroid similarity and best single-exemplar similarity."""
    return CENTROID_WEIGHT * centroid_sim + MAX_EXEMPLAR_WEIGHT * max_exemplar_sim


def find_outlier_takes(exemplars):
    """Indices of exemplar dicts whose average similarity to all the others is below the threshold."""
    return find_outlier_indices(np.array([e["vector"] for e in exemplars]))


def find_outlier_indices(vectors):
    """Row indices whose average similarity to all the other rows is below the threshold."""
    n = len(vectors)
    if n < 2:
        return []
    sims = cosine_matrix(vectors, vectors)
    np.fill_diagonal(sims, 0.0)  # a row is not "another" row
    means = sims.sum(axis=1) / (n - 1)
    return [int(i) for i in np.nonzero(means < OUTLIER_SIMILARITY_THRESHOLD)[0]]


def phrase_similarity(expected, heard):
    """Word-level similarity in [0, 1] between the expected and the heard text."""

    def words(text):  # lowercase, punctuation dropped
        return re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("\u2019", "'")).split()

    expected_words, heard_words = words(expected), words(heard)
    if not expected_words or not heard_words:
        return 0.0
    return difflib.SequenceMatcher(None, expected_words, heard_words, autojunk=False).ratio()


def score_against_profiles(probe, profiles):
    """{person: {"centroid", "max_exemplar", "combined"}} for one clip's embedding."""
    scores = {}
    for person, data in profiles.items():
        centroid_sim = cosine_similarity(probe, data.centroid)
        max_exemplar_sim = float(cosine_matrix(exemplar_vectors(data), np.asarray(probe)[None, :]).max())
        scores[person] = {
            "centroid": centroid_sim,
            "max_exemplar": max_exemplar_sim,
            "combined": combined_score(centroid_sim, max_exemplar_sim),
        }
    return scores


def pick_speaker(scores, threshold):
    """
    Decide from per-person scores.

    Returns (closest, best_score, confidence_percent, person) where `person` is the closest
    one only if best_score >= threshold, else None (nobody we know). confidence_percent is a
    softmax over the combined scores (TEMPERATURE); with one enrolled person it is always 100.
    """
    people = list(scores)
    combined = np.array([scores[p]["combined"] for p in people])
    probs = np.exp((combined - combined.max()) / TEMPERATURE)
    probs /= probs.sum()
    i = int(np.argmax(combined))
    closest, best_score = people[i], float(combined[i])
    person = closest if best_score >= threshold else None
    return closest, best_score, float(probs[i]) * 100, person


def calibrate_threshold(profiles):
    """
    Accept threshold, self-calibrated from the enrollment data alone.

    Leave-one-exemplar-out: score each stored exemplar against its own person (without it) and
    against everyone else, then pick the threshold where false accepts ~ false rejects.
    When many thresholds tie (genuine and impostor scores fully separated), the middle of the
    tied range is used, and the result is never lower than FALLBACK_THRESHOLD.

    Returns (threshold, eer). With fewer than two enrolled people there is no impostor data:
    returns (FALLBACK_THRESHOLD, None).
    """
    people = list(profiles)
    if len(people) < 2:
        return FALLBACK_THRESHOLD, None

    vectors = {p: np.asarray(exemplar_vectors(profiles[p]), dtype=np.float64) for p in people}
    centroids = {p: np.asarray(profiles[p].centroid, dtype=np.float64)[None, :] for p in people}
    genuine, impostor = [], []
    for person in people:
        v = vectors[person]
        if len(v) >= 2:
            # each exemplar against its own person WITHOUT itself: the centroid of the others...
            rest_mean = (v.sum(axis=0)[None, :] - v) / (len(v) - 1)
            rest_mean /= np.linalg.norm(rest_mean, axis=1, keepdims=True) + 1e-9
            centroid_sim = np.einsum("ij,ij->i", v, rest_mean) / (
                np.linalg.norm(v, axis=1) * np.linalg.norm(rest_mean, axis=1) + 1e-9
            )
            # ...and the closest of the others
            sims = cosine_matrix(v, v)
            np.fill_diagonal(sims, -np.inf)
            genuine.extend(combined_score(centroid_sim, sims.max(axis=1)))

        for other in people:
            if other == person:
                continue
            impostor.extend(
                combined_score(
                    cosine_matrix(v, centroids[other])[:, 0],
                    cosine_matrix(v, vectors[other]).max(axis=1),
                )
            )

    genuine, impostor = np.array(genuine), np.array(impostor)
    grid = np.linspace(0, 1, 500)
    far = np.array([np.mean(impostor >= t) for t in grid])  # impostors let in
    frr = np.array([np.mean(genuine < t) for t in grid])  # genuine speakers turned away
    gap = np.abs(far - frr)
    best = np.flatnonzero(gap <= gap.min() + 1e-12)  # all thresholds tied for best
    i = int(best[len(best) // 2])  # middle of the tied range, not the first
    return max(float(grid[i]), FALLBACK_THRESHOLD), float((far[i] + frr[i]) / 2)
