"""Full official ranking with a newly trained, validation-frozen CoCRAFT model."""
from pathlib import Path
from time import perf_counter
import jittor as jt
import numpy as np
from Models.CRAFT import experiment as base
from Models.CRAFT.data import DATA, arrays, check, now, official, read, sha, write
from .model import Candidates
from .selection import BATCH, SHUFFLE_SEED, shuffled
from .stream import Stream
from .evaluation import twice_rank
from .scratch import build, log


def evaluate(d, lock):
    name = lock['dataset']
    path = d/lock['checkpoint']
    check(sha(path) == lock['sha256'] and sha(d/'config.json') == lock['config_sha256'],
          'Training configuration or selected checkpoint changed')
    config = read(d/'config.json')
    check(all(sha(Path(__file__).resolve().parents[1]/p) == v
              for p, v in config['source_sha256'].items()), 'Model code changed before evaluation')
    base.reset_peak()
    net = build(lock['params'])
    with np.load(path, allow_pickle=False) as state:
        base.load(net, state)
    e, q, neg = official(name)
    rng = np.random.RandomState(SHUFFLE_SEED)
    t0 = perf_counter()
    graph = Stream(e, net.max_seq_length)
    ranks = np.empty(len(q), 'u1')
    peak = base.peak_mib()
    try:
        with jt.no_grad():
            for i in range(0, len(q), BATCH):
                sl = slice(i, i+BATCH)
                c, pos = shuffled(e, q[sl], neg[sl], rng)
                b, terms = graph.query(q[sl], c)
                y = Candidates(net, b, terms).score(**lock['prior']).numpy()
                ranks[sl] = twice_rank(y, pos)
                if i % 131072 == 0:
                    peak = base.peak_mib(peak)
                    log(name, 'tested', i+len(c), '/', len(q))
        jt.sync_all(True)
        elapsed = perf_counter()-t0
        peak = base.peak_mib(peak)
    finally:
        graph.close()
    check(ranks.min() >= 2 and ranks.max() <= 202 and len(q) == DATA[name]['test'],
          'Invalid official test ranks')
    arrays(d/'ranks.npz', twice_rank=ranks)
    mrr = float((2./ranks).mean())
    metrics = dict(**lock, model='CoCRAFT', mode='scratch', candidates=101, test_queries=len(q),
                   data=DATA[name], mrr=mrr, mrr_pct=mrr*100, test_seconds=elapsed,
                   test_peak_mib=peak, peak_gpu_mib=max(peak, lock['train_peak_mib']),
                   history='timestamp < query time', ranking='average rank including ties',
                   shuffle_seed=SHUFFLE_SEED, ranks_sha256=sha(d/'ranks.npz'),
                   frozen_sha256=sha(d/'frozen.json'), finished_utc=now())
    write(d/'metrics.json', metrics)
    log(name, 'test queries', len(q), 'MRR %', 100*mrr)
