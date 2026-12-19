"""Bounded batches of candidate-by-history co-citation evidence."""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, gettempdir
import weakref

import numpy as np
from Models.CRAFT.data import check
from Models.CoCitationMemory.model import _ids

HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def native():
    source = HERE / "stream.cpp"
    peer = HERE.parent / "CoCitationMemory/memory.cpp"
    key = hashlib.sha256(source.read_bytes()+peer.read_bytes()).hexdigest()[:16]
    win = os.name == "nt"
    lib = Path(gettempdir()) / ("cocraft-" + key + (".dll" if win else ".so"))
    if not lib.exists():
        with TemporaryDirectory(dir=lib.parent) as tmp:
            out = Path(tmp) / lib.name
            cmd = (["cl.exe", "/nologo", "/O2", "/MD", "/EHsc", "/std:c++17", "/openmp",
                    "/LD", str(source), "/link", "/OUT:"+str(out)] if win else
                   ["g++", "-O3", "-std=c++17", "-fopenmp", "-fPIC", "-shared",
                    str(source), "-o", str(out)])
            subprocess.run(cmd, check=True, cwd=tmp)
            if not lib.exists():
                out.replace(lib)
    dll = ct.CDLL(str(lib))
    ptr, integer = ct.c_void_p, ct.c_int
    ids = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    floats = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    dll.create_stream.argtypes, dll.create_stream.restype = [integer], ptr
    dll.destroy_stream.argtypes, dll.destroy_stream.restype = [ptr], None
    dll.query_stream.argtypes = [ptr, ids, integer, ids, integer, ids, integer, integer,
                                 ids, ids, floats]
    dll.query_stream.restype = integer
    return dll


class Stream:
    def __init__(self, events, width, threads=4):
        self.events = e = np.ascontiguousarray(events)
        check(e.ndim == 2 and e.dtype == np.int32 and e.shape[0] == 3 and
              0 < e.shape[1] < 2**31 and e[:2].min() > 0 and
              (e[2, 1:] >= e[2, :-1]).all(), "Expected chronological int32 events")
        check(0 < width <= 1024 and 0 < threads <= 128, "Invalid stream configuration")
        self.width, self.threads = width, threads
        self.lib = native()
        self.handle = self.lib.create_stream(width)
        if not self.handle:
            raise MemoryError("Cannot initialize co-citation graph")
        self.close = weakref.finalize(self, self.lib.destroy_stream, self.handle)

    def query(self, rows, candidates):
        q = _ids(rows, 1, allow_zero=True)
        c = _ids(candidates, 2)
        check(self.close.alive and 0 < len(q) == len(c) and c.shape[1] > 0,
              "Expected aligned rows and candidates on an open stream")
        h = np.zeros((len(q), self.width), 'i')
        last = np.empty_like(c)
        terms = np.zeros((*c.shape, self.width), 'f')
        status = self.lib.query_stream(self.handle, self.events, self.events.shape[1], q,
                                       len(q), c, c.shape[1], self.threads, h, last, terms)
        if status < 0:
            self.close()
            raise ValueError(f"Invalid chronological replay ({status})")
        return dict(h=h, c=c, t=self.events[2, q], last=last), terms
