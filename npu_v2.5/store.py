"""
Profiles in RAM, for `check` (test mode).

    store = ProfileStore(model.source)
    store.load()                      read voice_profiles/*.json from disk ONCE
    store.profiles                    {person: Profile}; checks read only this, never the disk
    store.add_sample(person, vector)  learn a clip: overwrites that person's OLDEST slot
    store.flush()                     write changed profiles to disk (and only those)
    store.ram_report()                what the profiles cost in memory

Fixed size: each Profile owns a block of MAX_EXEMPLARS slots, allocated when it is loaded.
The block is the same size with 3 samples or 100, and learning writes into it in place: once
it is full the oldest LEARNED clip is overwritten (the takes made by `train` are protected, see
PROTECT_ENROLLED_TAKES). So the memory used by profiles is the same at the end of a run as at
the start.

Same as storage: Profile.to_dict() gives exactly the dict that is saved to disk, in the same
format `train` writes, so existing profiles load unchanged and a flushed file equals the RAM copy.

Wear: disk is read at load and written only for profiles that changed, in batches (see
PROFILE_FLUSH_EVERY in config.py), never once per clip.
"""

import gc
import os
import time
import tracemalloc

import numpy as np

from config import MAX_EXEMPLARS, PROFILE_FLUSH_EVERY, PROFILES_DIR, PROTECT_ENROLLED_TAKES
from profiles import load_profile, save_profile, summarize
from scoring import cosine_matrix, find_outlier_indices
from timing import fmt_duration

# exemplar "volume" / "source" labels are stored as one byte each, via this small table
_LABELS = ["normal", "loud", "whisper", "adaptive", "enroll"]


def _label_code(text):
    if text not in _LABELS:
        _LABELS.append(text)
    return _LABELS.index(text)


class Profile:
    """One person's voice, in fixed-size arrays. All the arrays are allocated once, here."""

    def __init__(self, person, model_source, dim, capacity=MAX_EXEMPLARS):
        self.person = person
        self.model_source = model_source
        self.capacity = capacity
        self.vector_block = np.zeros((capacity, dim), dtype=np.float32)  # exemplar vectors
        self.volume = np.zeros(capacity, dtype=np.uint8)
        self.source = np.zeros(capacity, dtype=np.uint8)
        self.similarity = np.full(capacity, np.nan, dtype=np.float64)  # at accept; NaN = none
        self.age = np.zeros(capacity, dtype=np.uint32)  # when each slot was written (bigger = newer)
        self.next_age = 0
        self.centroid = np.zeros(dim, dtype=np.float32)
        self.n = 0  # slots in use
        self.stats = {"mean_pairwise": 1.0, "min_pairwise": 1.0, "max_pairwise": 1.0}
        self.flagged = []  # positions (oldest = 0) of takes that sound unlike the rest

    # --- reading ---

    @property
    def vectors(self):
        """The exemplar vectors in use, (n, d): a view into the block, not a copy."""
        return self.vector_block[: self.n]

    @property
    def nbytes(self):
        arrays = (self.vector_block, self.volume, self.source, self.similarity, self.age, self.centroid)
        return sum(a.nbytes for a in arrays)

    @property
    def n_enrolled(self):
        """Samples made by `train`."""
        return int(np.count_nonzero(self.source[: self.n] == _label_code("enroll")))

    @property
    def n_learned(self):
        return self.n - self.n_enrolled

    def _order(self):
        """Slot numbers from oldest sample to newest."""
        return np.argsort(self.age[: self.n], kind="stable")

    def anchor(self):
        """
        The enrolled voice: (unit centroid of the takes made by `train`, the lowest similarity
        any of those takes has to it). Learning never changes it, so it can't be drifted.
        A profile with no takes marked as enrolled (an old file) uses all its samples.
        """
        enrolled = self.source[: self.n] == _label_code("enroll")
        base = np.asarray(self.vectors[enrolled] if enrolled.any() else self.vectors, dtype=np.float64)
        centroid = base.mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-9
        return centroid, float(cosine_matrix(base, centroid[None, :]).min())

    # --- changing (all in place) ---

    def can_learn(self):
        """True if a new sample has somewhere to go (a free slot, or a learned one to replace)."""
        return self.n < self.capacity or not PROTECT_ENROLLED_TAKES or self.n_learned > 0

    def add(self, vector, volume="adaptive", source="adaptive", similarity=None):
        """
        Store one sample; True if it was stored. Once the block is full this overwrites the
        oldest LEARNED sample (enrolled takes are kept); if there is none, nothing is stored.
        """
        if self.n < self.capacity:
            slot = self.n
            self.n += 1
        else:
            candidates = np.arange(self.n)
            if PROTECT_ENROLLED_TAKES:
                candidates = candidates[self.source[: self.n] != _label_code("enroll")]
            if len(candidates) == 0:
                return False
            slot = int(candidates[np.argmin(self.age[candidates])])
        self.vector_block[slot] = vector
        self.age[slot] = self.next_age
        self.next_age += 1
        self.volume[slot] = _label_code(volume)
        self.source[slot] = _label_code(source)
        self.similarity[slot] = np.nan if similarity is None else similarity
        self.refresh()
        return True

    def refresh(self):
        """Recompute centroid, pairwise stats and flagged takes from the samples (in place)."""
        ordered = self.vector_block[self._order()]  # oldest -> newest, small and temporary
        centroid, self.stats = summarize(ordered)
        self.centroid[:] = centroid
        self.flagged = find_outlier_indices(ordered)

    # --- disk format ---

    @classmethod
    def from_dict(cls, data, capacity=MAX_EXEMPLARS):
        """Build from a saved profile dict. More samples than `capacity`: the newest are kept."""
        exemplars = data["exemplars"][-capacity:]
        dim = len(exemplars[0]["vector"]) if exemplars else len(data["centroid"])
        p = cls(data["person"], data.get("model_source"), dim, capacity)
        for i, e in enumerate(exemplars):
            p.vector_block[i] = e["vector"]
            p.volume[i] = _label_code(e.get("volume", "normal"))
            p.source[i] = _label_code(e.get("source", "enroll"))
            p.similarity[i] = e.get("similarity_to_centroid_at_accept", np.nan)
        p.n = len(exemplars)
        p.age[: p.n] = np.arange(p.n)  # the file lists samples oldest first
        p.next_age = p.n
        if len(exemplars) == len(data["exemplars"]):  # nothing cut off: keep exactly what is stored
            p.centroid[:] = data["centroid"]
            sim = data["enrollment_similarity"]
            p.stats = {k: sim[k] for k in ("mean_pairwise", "min_pairwise", "max_pairwise")}
            p.flagged = list(sim.get("flagged_takes", []))
        else:
            p.refresh()
        return p

    def to_dict(self):
        """The dict that is written to disk: the same format `train` saves."""
        exemplars = []
        for slot in self._order():
            e = {
                "vector": self.vector_block[slot].tolist(),
                "volume": _LABELS[self.volume[slot]],
                "source": _LABELS[self.source[slot]],
            }
            if not np.isnan(self.similarity[slot]):
                e["similarity_to_centroid_at_accept"] = float(self.similarity[slot])
            exemplars.append(e)
        return {
            "person": self.person,
            "model_source": self.model_source,
            "centroid": self.centroid.tolist(),
            "n_samples": self.n,
            "enrollment_similarity": {**self.stats, "flagged_takes": list(self.flagged)},
            "exemplars": exemplars,
        }


def rss_bytes():
    """This process's resident memory, or None where /proc isn't available."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        return None


def format_bytes(n):
    if n is None:
        return "n/a"
    return f"{n} B" if n < 1024 else f"{n / 1024:.1f} KiB" if n < 1024**2 else f"{n / 1024**2:.2f} MiB"


class ProfileStore:
    """Every enrolled profile for one speaker model, held in RAM. See the module docstring."""

    def __init__(self, model_source, flush_every=PROFILE_FLUSH_EVERY):
        self.model_source = model_source
        self.flush_every = flush_every
        self.profiles = {}  # filled once by load(); never added to or removed from afterwards
        self.skipped = []  # (person, their model_source) for profiles made with another model
        self._dirty = set()
        self._since_flush = 0
        self.disk_reads = 0
        self.disk_writes = 0
        self._traced = None  # measured by load()
        self._rss = None
        self.load_seconds = None
        self.last_flush_seconds = None  # how long the most recent write to disk took

    def load(self):
        """Read every profile from disk, once. Returns the skipped list (see `skipped`)."""
        started = time.perf_counter()
        tracing = tracemalloc.is_tracing()
        if not tracing:
            tracemalloc.start()
        gc.collect()
        traced_before = tracemalloc.get_traced_memory()[0]
        rss_before = rss_bytes()

        for person in sorted(p.stem for p in PROFILES_DIR.glob("*.json")):
            data = load_profile(person)
            self.disk_reads += 1
            if data.get("model_source") != self.model_source:
                self.skipped.append((person, data.get("model_source")))
                continue
            self.profiles[person] = Profile.from_dict(data)
            del data

        gc.collect()
        self._traced = tracemalloc.get_traced_memory()[0] - traced_before
        rss_after = rss_bytes()
        self._rss = None if rss_before is None or rss_after is None else rss_after - rss_before
        if not tracing:
            tracemalloc.stop()
        self.load_seconds = time.perf_counter() - started
        return self.skipped

    def add_sample(self, person, vector, similarity=None):
        """
        Learn one clip into `person`'s profile: RAM first, then disk per the flush policy (by
        default right away). Returns False, changing nothing, if the profile has no room.
        """
        if not self.profiles[person].add(vector, "adaptive", "adaptive", similarity):
            return False
        self._dirty.add(person)
        self._since_flush += 1
        if self.flush_every and self._since_flush >= self.flush_every:
            self.flush()
        return True

    def flush(self):
        """Write the profiles that changed since the last write. Nothing changed = no write."""
        started = time.perf_counter()
        for person in sorted(self._dirty):
            save_profile(person, self.profiles[person].to_dict())
            self.disk_writes += 1
        if self._dirty:
            self.last_flush_seconds = time.perf_counter() - started
        self._dirty.clear()
        self._since_flush = 0

    @property
    def dirty(self):
        return sorted(self._dirty)

    def ram_report(self):
        """
        What the profiles cost in memory.

        array_bytes   exact size of the profile arrays; the same before and after any learning
        traced_bytes  everything Python kept allocated for them at load (arrays + bookkeeping)
        rss_bytes     how much the process's resident memory grew while loading (includes
                      allocator overhead, so it reads a little higher; None off Linux)
        """
        return {
            "people": len(self.profiles),
            "samples": sum(p.n for p in self.profiles.values()),
            "slots": sum(p.capacity for p in self.profiles.values()),
            "array_bytes": sum(p.nbytes for p in self.profiles.values()),
            "traced_bytes": self._traced,
            "rss_bytes": self._rss,
            "disk_reads": self.disk_reads,
            "disk_writes": self.disk_writes,
            "load_seconds": self.load_seconds,
        }

    def describe_ram(self):
        r = self.ram_report()
        return (
            f"profiles in RAM: {r['people']} people, {r['samples']} samples in {r['slots']} fixed slots, "
            f"arrays {format_bytes(r['array_bytes'])}, python total {format_bytes(r['traced_bytes'])}, "
            f"process +{format_bytes(r['rss_bytes'])}; disk reads {r['disk_reads']}, writes {r['disk_writes']}; "
            f"loaded in {fmt_duration(r['load_seconds'])}"
        )
