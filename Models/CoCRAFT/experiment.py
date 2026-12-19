"""Validation and full prequential evaluation with a frozen CRAFT checkpoint."""
import argparse
import gc
from pathlib import Path
import numpy as np
import jittor as jt

from Models.CRAFT import experiment as base
from Models.CRAFT.data import DATA, RESULTS, check, gpu, now, read, sha, write
from .model import CoCRAFT
from .selection import select


def sources():
    here = Path(__file__).resolve().parent
    files = [here / name for name in ('model.py', 'selection.py', 'stream.py', 'stream.cpp', 'experiment.py')]
    files += list((here.parent/'CRAFT').glob('*.py'))
    files += [here.parent/'CoCitationMemory'/name for name in ('model.py', 'memory.cpp')]
    return {f.relative_to(here.parent).as_posix(): sha(f) for f in files}


def run(name, phase):
    d = RESULTS/'fresh'/'CoCRAFT'/name
    src = RESULTS/'fresh'/'CRAFT'/name
    meta = read(src/'frozen.json')
    path = src/meta['checkpoint']
    check(sha(path) == meta['sha256'], 'Changed CRAFT weights')
    source = sources()
    lock = None
    if (d/'frozen.json').exists():
        lock = read(d/'frozen.json')
        check(lock['base'] == meta and lock['source_sha256'] == source and
              lock['validation_sha256'] == sha(d/'validation.json') and lock['dataset'] == name,
              'Frozen experiment inputs changed. Use a separate results directory.')
        if phase == 'select' or (d/'metrics.json').exists():
            print(name, 'already complete for phase', phase)
            return
    check(phase != 'test' or lock, 'Select on the validation prefix first')
    gpu()
    base.reset_peak()
    np.random.seed(base.SEED)
    jt.set_global_seed(base.SEED)
    net = CoCRAFT(**meta['params'])
    net.set_min_idx(1, 1)
    with np.load(path, allow_pickle=False) as state:
        base.load(net, state)
    if not lock:
        info, grid = select(name, net)
        write(d/'validation.json', grid)
        lock = dict(model='CoCRAFT', dataset=name, base=meta,
                    source_sha256=source, validation_sha256=sha(d/'validation.json'),
                    frozen_utc=now(), **info)
        write(d/'frozen.json', lock)
        print(now(), name, 'frozen', lock['selected'], lock['variants'], flush=True)
    if phase != 'select':
        gc.collect()
        jt.sync_all(True)
        jt.gc()
        from .evaluation import evaluate
        evaluate(net, d, read(d/'frozen.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=DATA)
    parser.add_argument('--phase', choices=['select', 'test', 'all'], default='all')
    args = parser.parse_args()
    run(args.dataset, args.phase)
