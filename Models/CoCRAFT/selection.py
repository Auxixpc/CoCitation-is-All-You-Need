"""Choose coefficients using the training and validation prefix only."""
import time
import numpy as np
import jittor as jt

from Models.CRAFT.data import check, prefix, now
from Models.CRAFT.test import reciprocal_rank
from Models.CRAFT.experiment import peak_mib
from .stream import Stream
from .model import Candidates, SCALE


BATCH = 256
VAL_LIMIT = 16384
NEG_SEED = 20261216
SHUFFLE_SEED = 732106
BETAS = (0, .125, .25, .5, 1., 2.)
WEIGHTS = (.0625, .125, .25, .5, 1., 2., 4., 8., 16., 32., 64., 128.)
HALF_LIVES = (0, 16, 4, 1)


def validation_candidates(pool, positive, seed=NEG_SEED):
    """100 distinct training destinations per validation query, excluding the positive."""
    check(len(pool) > 100, 'Need at least 101 unique training destinations')
    rng = np.random.RandomState(seed)
    neg = rng.choice(pool, size=(len(positive), 100))
    while True:
        order = neg.argsort(axis=1)
        duplicates = np.diff(np.take_along_axis(neg, order, axis=1), axis=1) == 0
        i, j = np.nonzero(duplicates)
        replace = neg == positive[:, None]
        replace[i, order[i, j+1]] = True
        if not replace.any():
            return neg
        neg[replace] = rng.choice(pool, size=int(replace.sum()))


def shuffled(events, rows, negatives, rng):
    c = np.column_stack((events[1, rows], negatives)).astype('i', copy=False)
    perm = rng.random_sample(c.shape).argsort(axis=1)
    return np.take_along_axis(c, perm, axis=1), perm.argmin(1)


def choose(logits, features, pos):
    # Features and logits come from Jittor. Only the grid's affine combinations
    # and the common average-tie ranking metric are evaluated on the CPU.
    grid, best = [], {}
    for beta, z in logits.items():
        for weight in (0,) + WEIGHTS:
            mode = ('joint' if weight else 'attention') if beta else ('score' if weight else 'CRAFT')
            for half in HALF_LIVES if weight else (0,):
                y = z + weight * features[half] if weight else z
                mrr = float(reciprocal_rank(y, pos).mean())
                params = dict(beta=beta, weight=weight, half_life=half)
                record = dict(mode=mode, params=params, validation_mrr=mrr)
                grid.append(record)
                if mode not in best or best[mode]['validation_mrr'] < mrr:
                    best[mode] = record
    # Stable ties prefer the original model, then scoring, attention, joint.
    selected = max(best, key=lambda mode: best[mode]['validation_mrr'])
    return selected, best, grid


def select(name, net):
    tic = time.perf_counter()
    tr, dev = prefix(name)
    rows = tr.shape[1] + np.flatnonzero(dev[3] == 1)
    total = len(rows)
    rows = rows[np.linspace(0, total-1, min(VAL_LIMIT, total), dtype='i')].astype('i')
    e = np.concatenate((tr, dev[:3]), axis=1)
    neg = validation_candidates(np.unique(tr[1]), e[1, rows])
    del tr, dev
    rng = np.random.RandomState(SHUFFLE_SEED)
    shape = (len(rows), 101)
    logits = {beta: np.empty(shape, 'f') for beta in BETAS}
    features = {h: np.empty(shape, 'f') for h in HALF_LIVES}
    positive = np.empty(len(rows), 'i')
    graph = Stream(e, net.max_seq_length)
    try:
        with jt.no_grad():
            for i in range(0, len(rows), BATCH):
                sl = slice(i, i+BATCH)
                c, positive[sl] = shuffled(e, rows[sl], neg[sl], rng)
                batch, terms = graph.query(rows[sl], c)
                pred = Candidates(net, batch, terms)
                for beta, z in logits.items():
                    z[sl] = pred.logits(beta).numpy()
                for half, f in features.items():
                    f[sl] = pred.feature(half).numpy()
                if i % 4096 == 0:
                    print(now(), name, 'validation', i+len(c), '/', len(rows), flush=True)
    finally:
        graph.close()
    selected, best, grid = choose(logits, features, positive)
    info = dict(validation_queries=len(rows), validation_available=total,
                validation_sampling='evenly spaced split=1 rows in chronological order',
                negatives='100 distinct uniform training destinations excluding positive',
                negative_seed=NEG_SEED, shuffle_seed=SHUFFLE_SEED, batch_size=BATCH, scale=SCALE,
                selection_metric='validation MRR with average ties', selected=selected,
                variants=best, selection_peak_mib=peak_mib(), selection_seconds=time.perf_counter()-tic)
    return info, grid
