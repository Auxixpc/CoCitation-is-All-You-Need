"""Normalized branch of the original two-mode CPU benchmark, with Linux support."""
import ctypes as ct
from functools import lru_cache
from operator import index
import os
from pathlib import Path
import subprocess
import tempfile
import weakref

import numpy as np
from Models.CRAFT.data import check, sha
from Models.CoCitationMemory.model import _ids, _times

HERE = Path(__file__).resolve().parents[2] / 'Models' / 'CoCitationCount'


@lru_cache(maxsize=1)
def native():
    source = HERE/'scorers.cpp'
    base = HERE.parent/'CoCitationMemory/memory.cpp'
    win = os.name == 'nt'
    key = 'CCM-'+sha(source)[:12]+sha(base)[:12]
    binary = Path(tempfile.gettempdir())/(key+('.dll' if win else '.so'))
    if not binary.is_file():
        with tempfile.TemporaryDirectory(dir=binary.parent) as cwd:
            pending = Path(cwd)/binary.name
            if win:
                cmd = ['cl.exe', '/nologo', '/O2', '/EHsc', '/MD', '/std:c++17', '/openmp',
                       '/LD', str(source), '/link', '/EXPORT:make_state',
                       '/EXPORT:release_state', '/EXPORT:fit_state', '/EXPORT:replay_state',
                       '/OUT:'+str(pending)]
            else:
                cmd = ['g++', '-O3', '-std=c++17', '-shared', '-fPIC', '-fopenmp',
                       '-D__popcnt64=__builtin_popcountll', str(source), '-o', str(pending)]
            subprocess.run(cmd, cwd=cwd, check=True)
            try:
                pending.rename(binary)
            except FileExistsError:
                pass
    lib = ct.CDLL(str(binary))
    h, i = ct.c_void_p, ct.c_int
    ids = np.ctypeslib.ndpointer(dtype='int32', flags='C_CONTIGUOUS')
    out = np.ctypeslib.ndpointer(dtype='float32', flags='C_CONTIGUOUS')
    lib.make_state.argtypes, lib.make_state.restype = [i, i], h
    lib.release_state.argtypes, lib.release_state.restype = [h], None
    lib.fit_state.argtypes, lib.fit_state.restype = [h, ids, ids, ids, i], i
    lib.replay_state.argtypes = [h, ids, ids, ids, i, ids, ids, ids, i, i, out]
    lib.replay_state.restype = i
    return lib


class NormalizedReplay:
    """Read queries chronologically. Only edges at times strictly before the query are visible."""

    def __init__(self, events, prefix=0, max_history=60, threads=12):
        e = np.asarray(events)
        n, k, threads = map(index, (prefix, max_history, threads))
        check(e.ndim == 2 and e.shape[0] == 3 and e.dtype == np.int32
              and 0 <= n <= e.shape[1] < 2**31 and 1 <= k <= 1024 and 1 <= threads <= 128,
              'Invalid event matrix, prefix, width or threads')
        check((e[:2] > 0).all() and (e[2] >= 0).all() and (e[2, 1:] >= e[2, :-1]).all(),
              'Expected positive node IDs and chronological event times')
        self.events = np.ascontiguousarray(e)
        self.cursor, self.k, self.last = n, k, -1
        self.lib = native()
        self.handle = self.lib.make_state(k, threads)
        if not self.handle:
            raise MemoryError('Could not allocate normalized co-citation memory')
        self.close = weakref.finalize(self, self.lib.release_state, self.handle)
        if self.lib.fit_state(self.handle, *self.events, n):
            self.close()
            raise ValueError('Could not initialize history')

    def predict(self, sources, timestamps, candidates):
        src, ts, cand = _ids(sources, 1), _ids(_times(timestamps), 1, True), _ids(candidates, 2, True)
        check(self.close.alive and 0 < len(src) == len(ts) == len(cand)
              and cand.shape[1] and len(src)*max(cand.shape[1], self.k) < 2**31,
              'Misaligned queries or closed memory')
        e, start = self.events, self.cursor
        check(ts[0] >= self.last and (not start or ts[0] > e[2, start-1]),
              'History includes the query time or time moved backwards')
        out = np.zeros((*cand.shape, self.k), dtype=np.float32)
        advanced = self.lib.replay_state(self.handle, *e[:, start:], e.shape[1]-start,
                                         src, ts, cand, *cand.shape, out)
        if advanced < 0 or start+advanced != int(e[2].searchsorted(ts[-1], side='left')):
            self.close()
            raise ValueError('Invalid replay cutoff or native allocation error')
        self.cursor += advanced
        self.last = int(ts[-1])
        return out.sum(axis=2)
