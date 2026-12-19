"""Chronological CRAFT inputs from raw event arrays. Both edge directions count."""
from collections import defaultdict, deque
import numpy as np

def batches(events, rows, negatives, width, batch_size=256):
    src, dst, ts = map(np.asarray, events)
    rows = np.asarray(rows)
    negatives = np.asarray(negatives).reshape(len(rows), -1)
    if width < 1 or (np.diff(ts) < 0).any() or (np.diff(rows) <= 0).any():
        raise ValueError("Expected time-ordered events and increasing query rows")
    histories = defaultdict(lambda: deque(maxlen=width))
    last_seen = {}
    cursor = 0
    for i in range(0, len(rows), batch_size):
        idx = rows[i:i+batch_size]
        h = np.zeros((len(idx), width), dtype=np.int32)
        c = np.column_stack((dst[idx], negatives[i:i+len(idx)])).astype(np.int32)
        last = np.empty_like(c)
        for j, r in enumerate(idx):
            while cursor < r and ts[cursor] < ts[r]:
                u, v = int(src[cursor]), int(dst[cursor])
                histories[u].append(v)
                histories[v].append(u)
                last_seen[u] = last_seen[v] = int(ts[cursor])
                cursor += 1
            seq = histories.get(int(src[r]), ())
            h[j, :len(seq)] = list(seq)
            last[j] = [last_seen.get(int(v), -100000) for v in c[j]]
        yield dict(h=h, c=c, t=ts[idx].astype(np.int32), last=last)
