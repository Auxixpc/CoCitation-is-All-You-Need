"""Exact temporal features for shuffled positive/negative training batches."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, gettempdir
import weakref

import numpy as np
from Models.CRAFT.data import check, sha
from Models.CRAFT.recent import history, negative_times
from .stream import Stream


@lru_cache(maxsize=1)
def native():
    source = Path(__file__).with_name('temporal.cpp')
    win = os.name == 'nt'
    path = Path(gettempdir())/('cocraft-index-'+sha(source)[:16]+('.dll' if win else '.so'))
    if not path.exists():
        with TemporaryDirectory(dir=path.parent) as tmp:
            out = Path(tmp)/path.name
            cmd = (['cl.exe','/nologo','/O2','/MD','/EHsc','/std:c++17','/LD',
                    str(source),'/link','/OUT:'+str(out)] if win else
                   ['g++','-O3','-std=c++17','-fPIC','-shared',str(source),'-o',str(out)])
            subprocess.run(cmd, check=True, cwd=tmp)
            if not path.exists():
                out.replace(path)
    dll = ct.CDLL(str(path))
    ptr, integer = ct.c_void_p, ct.c_int
    ids = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    floats = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    dll.build_index.argtypes, dll.build_index.restype = [ids, integer], ptr
    dll.free_index.argtypes, dll.free_index.restype = [ptr], None
    dll.common_terms.argtypes = [ptr, ids, ids, ids, ids, integer, integer, integer, floats]
    dll.common_terms.restype = None
    return dll


class TemporalIndex:
    def __init__(self, events):
        e = np.ascontiguousarray(events)
        check(e.ndim == 2 and e.dtype == np.int32 and e.shape[0] == 3 and
              0 < e.shape[1] < 2**30 and e[:2].min() > 0 and
              (e[2, 1:] >= e[2, :-1]).all(), 'Expected chronological int32 events')
        self.lib = native()
        self.handle = self.lib.build_index(e, e.shape[1])
        if not self.handle:
            raise MemoryError('Cannot build incoming source index')
        self.close = weakref.finalize(self, self.lib.free_index, self.handle)

    def terms(self, sources, times, histories, candidates):
        u, t, h, c = map(np.ascontiguousarray, (sources, times, histories, candidates))
        check(self.close.alive and h.ndim == c.ndim == 2 and
              u.shape == t.shape == (len(h),) and len(h) == len(c) and
              h.shape[1] > 0 and c.shape[1] > 0, 'Unaligned index query')
        out = np.zeros((*c.shape, h.shape[1]), 'f')
        self.lib.common_terms(self.handle, u, t, h, c, len(u), h.shape[1], c.shape[1], out)
        return out


class TrainingData:
    def __init__(self, tr, width, batch_size):
        self.tr, self.bs = tr, batch_size
        self.capacity = int(tr[:2].max())
        n = tr.shape[1]
        self.h = np.empty((n, width), 'i')
        lp = np.empty((n, 1), 'i')
        history(tr, None, np.ascontiguousarray(tr[1, :, None]), width, self.h, lp)
        self.lp = lp[:, 0]
        self.index = TemporalIndex(tr)
        self.positive = {}

    def batch(self, start, neg, ln):
        sl = slice(start, start+self.bs)
        h = self.h[sl]
        if not h.any():
            return None
        u, pos, t = self.tr[:, sl]
        c = np.column_stack((pos, neg[sl]))
        b = dict(h=h, c=c, t=t, last=np.column_stack((self.lp[sl], ln[sl])))
        # Only positives are invariant across epochs. Negatives and their clocks
        # are reconstructed from the original per-epoch CRAFT generator.
        if start not in self.positive:
            p = self.index.terms(u, t, h, c)
            self.positive[start] = p[:, 0].copy()
        else:
            pn = self.index.terms(u, t, h, neg[sl, None])
            p = np.stack((self.positive[start], pn[:, 0]), axis=1)
        return b, p

    def batches(self, starts, neg):
        ln = negative_times(self.tr, neg, self.capacity)
        # Prepare CPU features ahead of CUDA without reordering any BPR steps.
        pending = deque()
        with ThreadPoolExecutor(max_workers=2) as pool:
            for s in starts:
                pending.append(pool.submit(self.batch, int(s), neg, ln))
                if len(pending) == 6:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()


def validation_data(tr, dev, width):
    rows = tr.shape[1]+np.flatnonzero(dev[3] == 1).astype('i')
    n = len(rows)
    e = np.concatenate((tr, dev[:3]), axis=1)
    lo, hi = int(tr[1].min()), int(tr[1].max())
    neg = np.random.RandomState(1).randint(lo, hi+1, size=n, dtype='i')
    c = np.column_stack((e[1, rows], neg))
    # Unlike training, dev only needs one chronological pass with fixed negatives.
    out = dict(h=np.empty((n, width), 'i'), c=c, t=e[2, rows], last=np.empty_like(c))
    terms = np.empty((n, 2, width), 'f')
    graph = Stream(e, width)
    try:
        for i in range(0, n, 8192):
            sl = slice(i, i+8192)
            b, terms[sl] = graph.query(rows[sl], c[sl])
            out['h'][sl] = b['h']
            out['last'][sl] = b['last']
    finally:
        graph.close()
    return out, terms
