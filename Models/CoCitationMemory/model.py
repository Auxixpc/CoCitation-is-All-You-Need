"""Parameter-free online link prediction from directed common sources."""

import ctypes
import hashlib
from functools import lru_cache
from operator import index
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
import weakref

import numpy as np

HERE = Path(__file__).resolve().parent
from tempfile import gettempdir
CACHE = Path(gettempdir()) / "five-models-native"
INT32_MAX = np.iinfo(np.int32).max


@lru_cache(maxsize=1)
def _library():
    source = HERE / "memory.cpp"
    CACHE.mkdir(parents=True, exist_ok=True)
    windows = os.name == "nt"
    binary = CACHE / ("memory-" + hashlib.sha256(source.read_bytes()).hexdigest()[:16]
                      + (".dll" if windows else ".so"))
    if not binary.is_file():
        with TemporaryDirectory(dir=CACHE) as tmp:
            pending = Path(tmp) / binary.name
            if windows:
                command = ["cl.exe", "/nologo", "/O2", "/EHsc", "/MD", "/std:c++17", "/openmp",
                           "/LD", str(source), "/link", "/EXPORT:new_memory", "/EXPORT:free_memory",
                           "/EXPORT:observe", "/EXPORT:predict", "/OUT:" + str(pending)]
            else:
                command = ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-fopenmp",
                           str(source), "-o", str(pending)]
            subprocess.run(command, cwd=tmp, check=True)
            try:
                pending.rename(binary)
            except FileExistsError:
                pass
    lib = ctypes.CDLL(str(binary))
    ids = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    values = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    handle, integer = ctypes.c_void_p, ctypes.c_int
    lib.new_memory.argtypes, lib.new_memory.restype = [integer], handle
    lib.free_memory.argtypes, lib.free_memory.restype = [handle], None
    lib.observe.argtypes, lib.observe.restype = [handle, ids, ids, ctypes.c_size_t], integer
    lib.predict.argtypes, lib.predict.restype = [handle, ids, ids, integer, integer, integer, values], None
    return lib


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


class CoCitationMemory:
    """Observe real edges, then predict at a time later than every observed edge."""

    def __init__(self, max_history=60, threads=1):
        self._width, self._threads = index(max_history), index(threads)
        if not (1 <= self._width <= INT32_MAX and 1 <= self._threads <= INT32_MAX):
            raise ValueError("History width and thread count must be positive int32 values")
        self._lib = _library()
        self._handle = self._lib.new_memory(self._width)
        if not self._handle:
            raise MemoryError("Could not create co-citation memory")
        self._release = weakref.finalize(self, self._lib.free_memory, self._handle)
        self._lock = Lock()
        self._last_time = None
        self._events_seen = 0

    @property
    def last_observed_time(self):
        return self._last_time

    @property
    def events_seen(self):
        return self._events_seen

    def observe(self, sources, destinations, timestamps):
        src, dst, ts = _ids(sources, 1), _ids(destinations, 1), _times(timestamps)
        if not (src.shape == dst.shape == ts.shape):
            raise ValueError("Each observed edge needs a source, destination and timestamp")
        if not len(ts):
            return
        with self._lock:
            if self._last_time is not None and int(ts[0]) < self._last_time:
                raise ValueError("Events arrived out of chronological order")
            if not self._release.alive:
                raise RuntimeError("The memory is unavailable after a failed update")
            if self._lib.observe(self._handle, src, dst, len(src)):
                self._release()
                raise MemoryError("Could not store the observed edges")
            self._last_time = int(ts[-1])
            self._events_seen += len(ts)

    def predict(self, sources, candidates, at):
        """Return [queries, candidates] scores. The candidate columns are interchangeable."""
        at = index(at)
        src, cand = _ids(sources, 1), _ids(candidates, 2, allow_zero=True)
        if len(src) != len(cand):
            raise ValueError("Expected one candidate row per source")
        # The original rule sums float32 contributions in chronological order, including padding.
        with self._lock:
            if self._last_time is not None and at <= self._last_time:
                raise ValueError("Prediction requires every observed edge to be strictly earlier than the query")
            if not self._release.alive:
                raise RuntimeError("The memory is unavailable after a failed update")
            terms = np.zeros((*cand.shape, self._width), dtype=np.float32)
            self._lib.predict(self._handle, src, cand, len(src), cand.shape[1], self._threads, terms)
        return terms.sum(axis=2)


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
