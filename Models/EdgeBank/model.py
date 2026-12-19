"""Unlimited directed EdgeBank, extracted from the inline rule in EdgeBank/evaluate.py."""
from collections import defaultdict
import numpy as np

class EdgeBank:
    def __init__(self):
        self.outgoing = defaultdict(set)
        self.events_seen = 0
        self.last_time = None

    def observe(self, sources, destinations, timestamps):
        u, v, t = map(np.asarray, (sources, destinations, timestamps))
        if u.ndim != 1 or u.shape != v.shape or u.shape != t.shape:
            raise ValueError("Misaligned event vectors")
        if not len(t):
            return
        if (np.diff(t) < 0).any() or (self.last_time is not None and t[0] < self.last_time):
            raise ValueError("Expected chronological events")
        for src, dst in zip(u.tolist(), v.tolist()):
            self.outgoing[src].add(dst)
        self.last_time = int(t[-1])
        self.events_seen += len(t)

    def predict(self, sources, candidates, at):
        if self.last_time is not None and self.last_time >= at:
            raise ValueError("History contains a current or future event")
        candidates = np.asarray(candidates)
        if candidates.ndim != 2 or len(candidates) != len(sources):
            raise ValueError("One candidate row per source required")
        scores = np.zeros(candidates.shape, dtype=np.uint8)
        for i, u in enumerate(sources):
            neighbors = self.outgoing.get(int(u))
            if neighbors:
                scores[i] = [v in neighbors for v in candidates[i].tolist()]
        return scores


# This replay belongs to EdgeBank. All queries at t see only edges with time < t.
INT32_MAX = np.iinfo(np.int32).max


def _ids(values, ndim, allow_zero=False):
    data = np.asarray(values)
    if (data.ndim != ndim or (data.size and
            (data.dtype.kind not in "iu" or data.min() < (0 if allow_zero else 1) or data.max() > INT32_MAX))):
        raise ValueError("Expected integer node IDs in the supported int32 range")
    return np.ascontiguousarray(data, dtype=np.int32)


def _times(values):
    data = np.asarray(values)
    if data.ndim != 1 or (data.size and (data.dtype.kind not in "iu" or np.any(data[1:] < data[:-1]))):
        raise ValueError("Expected chronological integer timestamps")
    return data


class ChronologicalReplay:
    """Supply the model only real events with timestamp strictly before each query."""

    def __init__(self, model, sources, destinations, timestamps, *, initial_events=0):
        self.initial_events = initial_events
        self.model = model
        self.src, self.dst, self.ts = _ids(sources, 1), _ids(destinations, 1), _times(timestamps)
        if not (self.src.shape == self.dst.shape == self.ts.shape) or model.events_seen != initial_events:
            raise ValueError("Replay needs aligned events and the declared initial prefix")
        self.last_query_time = None

    def predict(self, sources, times, candidates):
        src, ts, cand = _ids(sources, 1), _times(times), _ids(candidates, 2, allow_zero=True)
        if not (len(src) == len(ts) == len(cand)):
            raise ValueError("Query sources, timestamps and candidate rows are misaligned")
        out = np.empty(cand.shape, dtype=np.float32)
        if not len(ts):
            return out
        if self.last_query_time is not None and int(ts[0]) < self.last_query_time:
            raise ValueError("Query batches arrived out of chronological order")
        cutoffs = self.ts.searchsorted(ts, side="left")
        start = 0
        for end in [*(np.flatnonzero(cutoffs[1:] != cutoffs[:-1]) + 1), len(ts)]:
            cutoff = int(cutoffs[start])
            cursor = self.model.events_seen - self.initial_events
            if cursor < cutoff:
                self.model.observe(self.src[cursor:cutoff], self.dst[cursor:cutoff], self.ts[cursor:cutoff])
            out[start:end] = self.model.predict(src[start:end], cand[start:end], at=int(ts[start]))
            start = end
        self.last_query_time = int(ts[-1])
        return out
