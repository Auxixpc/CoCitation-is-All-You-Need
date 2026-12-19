"""Validate all eight course inputs, including the four not in the training manifest."""
import json
from pathlib import Path
import zlib
import numpy as np
from Models.CRAFT.data import check, folder, official

DATA = json.loads((Path(__file__).resolve().parents[2] / "configs/data.json").read_text(encoding="utf8"))


def verify_file(path, meta):
    check(path.stat().st_size == meta['size'], 'File size mismatch: '+str(path))
    crc = 0
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            crc = zlib.crc32(chunk, crc)
    check(crc == meta['crc32'], 'CRC32 mismatch: '+str(path))


def load_events(name):
    meta = DATA[name]
    if 'files' not in meta:
        return official(name)
    import pandas as pd
    for fname, info in meta['files'].items():
        verify_file(folder(name)/fname, info)
    cols = ['src', 'dst', 'time', 'split']
    frame = pd.read_csv(folder(name)/(name+'.csv'), usecols=cols, dtype='int32')
    e = np.ascontiguousarray(frame[cols[:3]].values.T, dtype='i')
    rows = np.flatnonzero(frame['split'].to_numpy() == 2).astype('i')
    ns = np.load(folder(name)/'test_ns.npy', mmap_mode='r', allow_pickle=False)
    check(len(rows) == meta['test'] and ns.shape == (len(rows), 100)
          and (np.diff(e[2]) >= 0).all() and e[2, rows[0]] == meta['first_test']
          and (e[:2] > 0).all(), 'Misaligned chronological test data')
    return e, rows, ns
