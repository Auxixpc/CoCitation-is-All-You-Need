"""Train CoCRAFT from random initialization under the original CRAFT protocol."""
import argparse
import gc
from importlib.metadata import version
import os
from pathlib import Path
import time

import jittor as jt
import numpy as np

from Models.CRAFT import experiment as base
from Models.CRAFT.data import DATA, RESULTS, check, gpu, now, prefix, read, sha, write
from .experiment import sources
from .model import Candidates, CoCRAFT
from .training_data import TrainingData, validation_data


BS, SEED = base.BS, base.SEED
LR, MAX_EPOCHS, PATIENCE = 0.0001, 100, 5


def log(*args):
    print(now(), 'CoCRAFT-scratch', *args, flush=True)


def coefficients(name):
    # Prefer the current validation selection when reproducing the entire pipeline.
    previous = RESULTS/'fresh'/'CoCRAFT'/name/'frozen.json'
    if previous.is_file():
        record = read(previous)
        check(record['dataset'] == name and
              sha(previous.with_name('validation.json')) == record['validation_sha256'],
              'Validation selection and grid do not match')
        return record['variants'][record['selected']]['params']
    config = Path(__file__).resolve().parents[2]/'configs'/'experiments.json'
    return read(config)['datasets'][name]['prior']


def settings(name, tr):
    here = Path(__file__).resolve().parent
    source = sources()
    for fn in ('scratch.py', 'training_data.py', 'temporal.cpp', 'scratch_test.py'):
        source['CoCRAFT/'+fn] = sha(here/fn)
    return dict(dataset=name, parameters=base.configuration(name, tr), prior=coefficients(name),
                initialization='random', optimizer='Adam', lr=LR, seed=SEED, batch_size=BS,
                max_epochs=MAX_EPOCHS, patience=PATIENCE, train_rows=tr.shape[1],
                validation_rows=DATA[name]['dev'], selection='mean validation AP over batches',
                negative_range=[int(tr[1].min()), int(tr[1].max())], data=DATA[name],
                source_sha256=source, versions={k: version(k) for k in
                ('numpy', 'pandas', 'jittor', 'jittor-geometric')})


def build(cfg):
    np.random.seed(SEED)
    jt.set_global_seed(SEED)
    net = CoCRAFT(**cfg)
    net.set_min_idx(1, 1)
    return net


def step(net, opt, batch, terms, params):
    # Both the pre-softmax bias and the residual affect the learned BPR margin.
    y = Candidates(net, batch, terms).score(**params)
    check(y.shape[1] == 2, 'Expected positive/negative BPR scores')
    loss = net.loss_fct(y[:, 0], y[:, 1])
    opt.zero_grad()
    opt.step(loss)
    return float(loss.item())


def validation_ap(net, validation, params):
    dev, terms = validation
    net.eval()
    scores = []
    with jt.no_grad():
        for i in range(0, len(terms), BS):
            sl = slice(i, i+BS)
            b = {k: v[sl] for k, v in dev.items()}
            z = Candidates(net, b, terms[sl]).score(**params).numpy()
            scores.append(base.ap_per_batch(z))
    return float(np.mean(scores))


def restore(path, net, opt, rng, starts, fingerprint):
    state = dict(epochs=[], best_ap=-1., best_epoch=0, patience=PATIENCE, seconds=0.,
                 resumes=0, config_sha256=fingerprint)
    partial = None
    if path.exists():
        state = base.resume(path, net, opt, rng, starts)
        state['resumes'] += 1
        check(state['config_sha256'] == fingerprint, 'Incompatible resume configuration')
        partial = state.pop('partial', None)
        if partial:
            check(partial['epoch'] == len(state['epochs'])+1 and
                  0 < partial['cursor'] <= len(starts) and
                  partial['cursor'] == partial['skipped'] + len(partial['losses']),
                  'Invalid in-epoch cursor')
        steps = sum(x['updates'] for x in state['epochs'])
        check(opt.n_step == steps + (len(partial['losses']) if partial else 0),
              'Invalid optimizer step in checkpoint')
    return state, partial


def fit(name, d):
    if (d/'frozen.json').exists():
        return read(d/'frozen.json')
    base.reset_peak()
    start = time.perf_counter()
    tr, dev = prefix(name)
    config = settings(name, tr)
    cfg, params = config['parameters'], config['prior']
    if (d/'config.json').exists():
        check(read(d/'config.json') == config, 'Training configuration has changed')
    else:
        write(d/'config.json', config)
    size, width = tr.shape[1], cfg['max_seq_length']
    net = build(cfg)
    opt = jt.nn.Adam(list(net.parameters()), lr=LR)
    rng = np.random.RandomState(SEED)
    starts = np.arange(0, size, BS)
    rng.shuffle(starts)
    latest = d/'resume.npz'
    state, partial = restore(latest, net, opt, rng, starts, sha(d/'config.json'))
    log(name, 'resume' if latest.exists() else 'random initialization', 'steps', opt.n_step,
        'epochs', len(state['epochs']), 'cursor', partial['cursor'] if partial else 0, params)
    train = TrainingData(tr, width, BS)
    validation = None
    state['setup_seconds'] = state.get('setup_seconds', 0.) + time.perf_counter()-start
    state['peak_mib'] = base.peak_mib(state.get('peak_mib', 0.))
    log(name, 'prepared', size, 'events in', round(time.perf_counter()-start, 1), 'seconds')
    for epoch in range(len(state['epochs'])+1, MAX_EPOCHS+1):
        if not state['patience']:
            break
        net.train()
        t0 = time.perf_counter() - (partial['elapsed_s'] if partial else 0.)
        before = np.random.RandomState(SEED)
        before.set_state(rng.get_state())
        order = starts.copy()
        neg = base.epoch_samples(rng, starts, size, *config['negative_range'])
        losses = partial['losses'] if partial else []
        skipped = partial['skipped'] if partial else 0
        cursor = partial['cursor'] if partial else 0
        partial = None
        next_save = time.perf_counter() + base.CHECKPOINT_SECONDS
        for j, item in enumerate(train.batches(starts[cursor:], neg), cursor+1):
            if item is None:
                skipped += 1
                continue
            b, p = item
            loss = step(net, opt, b, p, params)
            check(np.isfinite(loss), 'Nonfinite BPR loss')
            losses.append(loss)
            updates = len(losses)
            save = time.perf_counter() >= next_save or (epoch == 1 and updates == 1000)
            if save or updates in (1, 50, 500) or updates % 1000 == 0:
                state['peak_mib'] = base.peak_mib(state['peak_mib'])
                live = dict(updated_utc=now(), epoch=epoch, batch=j, batches=len(starts),
                            updates=updates, optimizer_steps=opt.n_step, mean_loss=float(np.mean(losses)),
                            elapsed_s=time.perf_counter()-t0, peak_mib=state['peak_mib'])
                write(d/'live.json', live)
                log(name, 'epoch', epoch, 'batch', j, '/', len(starts), 'steps', opt.n_step,
                    'mean loss', live['mean_loss'], 's', round(live['elapsed_s'], 1))
                if save:
                    block = dict(epoch=epoch, dataset=name, cursor=j, losses=losses,
                                 skipped=skipped, elapsed_s=live['elapsed_s'])
                    base.save_resume(latest, net, opt, before, order, dict(state, partial=block))
                    write(d/'progress.json', dict(live, saved_utc=now(), resumes=state['resumes']))
                    log(name, 'saved epoch', epoch, 'batch', j)
                    next_save = time.perf_counter() + base.CHECKPOINT_SECONDS
        check(losses and len(losses)+skipped == len(starts), 'Incomplete training epoch')
        if validation is None:
            log(name, 'preparing validation history', len(dev[3]))
            validation = validation_data(tr, dev, width)
        ap = validation_ap(net, validation, params)
        jt.sync_all(True)
        state['peak_mib'] = base.peak_mib(state['peak_mib'])
        elapsed = time.perf_counter()-t0
        state['seconds'] += elapsed
        row = dict(epoch=epoch, loss=float(np.mean(losses)), updates=len(losses),
                   skipped=skipped, ap=ap, elapsed_s=elapsed)
        state['epochs'].append(row)
        if ap > state['best_ap']:
            state.update(best_epoch=epoch, best_ap=ap)
            base.best(net, d/'best.npz')
        else:
            # Preserve CRAFT's cumulative patience counter.
            state['patience'] -= 1
        base.save_resume(latest, net, opt, rng, starts, state)
        write(d/'history.json', state)
        write(d/'progress.json', dict(saved_utc=now(), epoch=epoch, batch=len(starts),
              batches=len(starts), updates=len(losses), optimizer_steps=opt.n_step,
              resumes=state['resumes'], ap=ap))
        log(name, 'completed', row, 'best epoch', state['best_epoch'], 'patience', state['patience'])
    lock = dict(dataset=name, params=cfg, prior=params, checkpoint='best.npz', sha256=sha(d/'best.npz'),
                best_epoch=state['best_epoch'], best_ap=state['best_ap'], train_seconds=state['seconds'],
                setup_seconds=state['setup_seconds'], epochs=len(state['epochs']),
                train_peak_mib=state['peak_mib'], config_sha256=state['config_sha256'],
                training='CoCRAFT from scratch', resumes=state['resumes'], frozen_utc=now())
    write(d/'frozen.json', lock)
    return lock


def run(name, d):
    if (d/'metrics.json').is_file():
        log(name, 'already completed')
        return
    gpu()
    lock = fit(name, d)
    gc.collect()
    jt.sync_all(True)
    jt.gc()
    from .scratch_test import evaluate
    evaluate(d, lock)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=DATA)
    parser.add_argument('--scratch', required=True, action='store_true')
    args = parser.parse_args()
    folder = RESULTS/'scratch'/'CoCRAFT'/args.dataset
    folder.mkdir(exist_ok=True, parents=True)
    with (folder/'run.lock').open('a+b') as guard:
        guard.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.dataset, folder)
