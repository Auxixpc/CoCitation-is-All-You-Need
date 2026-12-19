import numpy as np
from .model import EdgeBank, ChronologicalReplay


def reciprocal_rank(scores, positive=0):
    scores = np.asarray(scores)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("Expected a finite matrix of candidate scores")
    pos = scores[np.arange(len(scores)), positive, None]
    rank = 1 + (scores > pos).sum(1) + 0.5 * ((scores == pos).sum(1) - 1)
    return 1.0 / rank


def replay(model, events, rows, negatives, batch_size=1024):
    """Feed only events strictly before each query, including past test interactions."""
    src, dst, times = events
    history = ChronologicalReplay(model, src, dst, times)
    rows = np.asarray(rows)
    if len(rows) != len(negatives) or np.any(np.diff(rows) <= 0):
        raise ValueError("Align the candidate file with chronological test rows")
    result = np.empty(len(rows))
    for start in range(0, len(rows), batch_size):
        sl = slice(start, start + batch_size)
        q = rows[sl]
        c = np.column_stack((dst[q], negatives[sl]))
        scores = history.predict(src[q], times[q], c)
        result[sl] = reciprocal_rank(scores)
    return result


def test(events, test_rows, negatives):
    # replay builds the initial memory once, then advances it between timestamps.
    rr = replay(EdgeBank(), events, test_rows, negatives)
    return float(rr.mean())
