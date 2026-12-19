"""Replay official candidates once, after the coefficients have been frozen."""
from pathlib import Path
from time import perf_counter
import numpy as np
import jittor as jt

from Models.CRAFT.data import DATA, RESULTS, arrays, check, now, official, read, sha, write
from Models.CRAFT.experiment import reset_peak, peak_mib
from Models.CRAFT.test import reciprocal_rank
from .model import Candidates
from .selection import BATCH, SHUFFLE_SEED, shuffled
from .stream import Stream


def twice_rank(z, pos):
    return np.rint(2.0 / reciprocal_rank(z, pos)).astype('u1')


def verify_reference(name, key, ranks):
    ref = RESULTS/'fresh'/key/name
    if not (ref/'metrics.json').exists():
        return None
    meta = read(ref/'metrics.json')
    check(sha(ref/'ranks.npz') == meta['ranks_sha256'], 'Changed reference ranks for '+key)
    with np.load(ref/'ranks.npz', allow_pickle=False) as file:
        reference = file['twice_rank']
    check(ranks.shape == reference.shape, 'Different queries for '+key)
    return int(np.count_nonzero(reference != ranks))


def evaluate(net, directory, lock):
    name, selected = lock['dataset'], lock['selected']
    reset_peak()
    e, rows, neg = official(name)
    n = len(rows)
    check(n == DATA[name]['test'] and neg.shape == (n, 100), 'Wrong evaluation split')
    configs = {key: val['params'] for key, val in lock['variants'].items()}
    ranks = {key: np.empty(n, 'u1') for key in [*configs, 'CoCitationMemory']}
    rng = np.random.RandomState(SHUFFLE_SEED)
    start = perf_counter()
    graph = Stream(e, net.max_seq_length)
    primary_seconds = perf_counter()-start
    peak = peak_mib()
    supported_rows = 0
    try:
        with jt.no_grad():
            for i in range(0, n, BATCH):
                # Time the chosen configuration first, from history construction
                # through the blocking GPU copy and ranking. Extra passes reuse it.
                tic = perf_counter()
                sl = slice(i, i+BATCH)
                candidates, pos = shuffled(e, rows[sl], neg[sl], rng)
                batch, terms = graph.query(rows[sl], candidates)
                pred = Candidates(net, batch, terms)
                z = pred.score(**configs[selected]).numpy()
                ranks[selected][sl] = twice_rank(z, pos)
                primary_seconds += perf_counter()-tic
                for key, params in configs.items():
                    if key != selected:
                        ranks[key][sl] = twice_rank(pred.score(**params).numpy(), pos)
                common = terms.sum(axis=2)
                ranks['CoCitationMemory'][sl] = twice_rank(common, pos)
                supported_rows += int((common.max(axis=1) > 0).sum())
                if i % 65536 == 0:
                    peak = peak_mib(peak)
                    print(now(), name, 'tested', i+len(candidates), '/', n, flush=True)
                del pred, batch, terms
        jt.sync_all(True)
        elapsed = perf_counter()-start
        peak = peak_mib(peak)
    finally:
        graph.close()

    mismatches = {k: verify_reference(name, k, ranks[k]) for k in ('CRAFT', 'CoCitationMemory')}
    check(all(v.min() >= 2 and v.max() <= 202 for v in ranks.values()), 'Invalid ranks')
    values = {k: float((2.0/v).mean()) for k, v in ranks.items()}
    r = ranks[selected]
    arrays(directory/'ranks.npz', twice_rank=r, **ranks)
    model = lock['base']
    result = dict(
        model='CoCRAFT', dataset=name, selected=selected, params=configs[selected],
        test_queries=n, candidates=101, mrr=values[selected], mrr_pct=100*values[selected],
        variants_mrr=values, reference_rank_mismatches=mismatches,
        better_than_craft=int((r < ranks['CRAFT']).sum()),
        worse_than_craft=int((r > ranks['CRAFT']).sum()), with_common_source=supported_rows,
        training='frozen CRAFT checkpoint plus validation grid search',
        train_seconds=model['train_seconds'], additional_training_seconds=0,
        selection_seconds=lock['selection_seconds'], test_seconds=primary_seconds,
        test_with_ablations_seconds=elapsed, test_with_ablations_peak_mib=peak,
        peak_gpu_mib=max(peak, lock['selection_peak_mib'], model['train_peak_mib']),
        timing='primary includes chronological replay, scoring and ranking, excludes other variants',
        ranking='average rank including ties', history='timestamp < query time',
        shuffle_seed=SHUFFLE_SEED, data=DATA[name], finished_utc=now(),
        ranks_sha256=sha(directory/'ranks.npz'), frozen_sha256=sha(directory/'frozen.json'),
        evaluation_sha256=sha(Path(__file__)))
    write(directory/'metrics.json', result)
    print(now(), name, selected, 'MRR', values, 'reference mismatches', mismatches, flush=True)
