"""
Profiles: one <person>.json per person in voice_profiles/.

safe_name / profile_path / load_profile / save_profile   storage (writes are crash-safe)
build_profile                                            exemplars -> the dict stored on disk
load_usable_profiles                                     everyone enrolled with the current model
"""

import json
import os
import re
import shutil
import tempfile

import numpy as np

from config import PROFILES_DIR
from scoring import cosine_matrix


def safe_name(name):
    """A name made safe for a filename: anything but letters, digits, '-' and '_' becomes '_'."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", name.strip()).strip("_")


def profile_path(person):
    return PROFILES_DIR / f"{person}.json"


def load_profile(person):
    """Return the person's profile dict, or None if they aren't enrolled."""
    path = profile_path(person)
    if not path.exists():
        return None
    with open(path, "r") as f:
        return json.load(f)


def save_profile(person, profile):
    """Write a profile dict to disk (via a temp file, so a crash can't leave half a profile)."""
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=PROFILES_DIR, prefix=".voice_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(profile, f, indent=2)
        shutil.move(tmp_path, profile_path(person))
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def summarize(embeddings):
    """
    The numbers every profile carries, from an (n, d) stack of exemplar vectors.

    Returns (centroid, stats): the unit-norm mean vector and the pairwise-similarity summary
    stored under "enrollment_similarity".
    """
    centroid = embeddings.mean(axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
    n = len(embeddings)
    pairwise = cosine_matrix(embeddings, embeddings)[np.triu_indices(n, k=1)] if n > 1 else [1.0]
    stats = {
        "mean_pairwise": float(np.mean(pairwise)),
        "min_pairwise": float(np.min(pairwise)),
        "max_pairwise": float(np.max(pairwise)),
    }
    return centroid, stats


def build_profile(person, exemplars, outlier_indices, model_source):
    """
    Assemble the on-disk profile dict from a list of exemplar dicts (each has a "vector").

    `outlier_indices` are the indices into `exemplars` that were flagged as inconsistent.
    `model_source` is SpeakerModel.source of the model that made the vectors.
    """
    embeddings = np.stack([np.array(e["vector"], dtype=np.float32) for e in exemplars])
    centroid, stats = summarize(embeddings)
    return {
        "person": person,
        "model_source": model_source,
        "centroid": centroid.tolist(),
        "n_samples": len(exemplars),
        "enrollment_similarity": {**stats, "flagged_takes": outlier_indices},
        "exemplars": exemplars,
    }


def load_usable_profiles(model_source):
    """
    Every enrolled person whose profile was made with `model_source`.

    Profiles from a different model are skipped: embeddings from different models live in
    unrelated spaces, so mixing them gives meaningless scores and corrupts calibration.

    Returns (profiles, skipped): {person: profile} and [(person, their_model_source), ...].
    """
    profiles, skipped = {}, []
    for person in sorted(p.stem for p in PROFILES_DIR.glob("*.json")):
        data = load_profile(person)
        if data.get("model_source") != model_source:
            skipped.append((person, data.get("model_source")))
            continue
        profiles[person] = data
    return profiles, skipped
