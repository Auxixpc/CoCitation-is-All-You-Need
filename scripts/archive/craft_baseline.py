"""Run JittorGeometric's CRAFT example on the course TGB-Seq splits and test candidates."""

import argparse
import json
import os
import platform
from pathlib import Path
from contextlib import contextmanager
import subprocess
import sys
import tempfile
from time import perf_counter

baseline_dir = Path(__file__).resolve().parent
workspace = baseline_dir.parents[1]
repo = Path(os.getenv('JITTOR_GEOMETRIC_ROOT', workspace / 'JittorGeometric'))
default_runs = workspace / 'runs' / 'archive'

# Table 8: recent neighbors, hidden/attention/embedding dropout, layers, training batch size.
paper_settings = {
    'GoogleLocal': (60, .2, .1, .2, 2, 200), 'YouTube': (90, .2, .2, .2, 2, 400),
    'Flickr': (90, .1, .1, .2, 1, 400), 'ML-20M': (60, .2, .2, .2, 1, 400),
    'Taobao': (60, .2, .1, .2, 2, 400), 'Yelp': (60, .2, .2, .2, 2, 400),
    'WikiLink': (60, .2, .2, .2, 1, 400),
}


def select_gpu(index, parser):
    if index < 0:
        parser.error('--gpu must be a non-negative integer')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is None:
        # Resolve the nvidia-smi index to a UUID regardless of CUDA's device ordering.
        card = subprocess.run(['nvidia-smi', '-i', str(index), '--query-gpu=uuid',
                               '--format=csv,noheader'], capture_output=True, text=True)
        device = card.stdout.strip()
        if card.returncode or not device.startswith('GPU-'):
            parser.error(f'nvidia-smi could not identify GPU {index}. Check the indices with nvidia-smi -L.')
    else:
        # An inherited mask may contain indices or UUIDs. Select within that list.
        devices = []
        for token in visible.split(','):
            token = token.strip()
            if not token or token == '-1':
                break
            devices.append(token)
        if index >= len(devices):
            parser.error(f'--gpu {index} is outside the visible list CUDA_VISIBLE_DEVICES={visible!r} '
                         f'({len(devices)} devices, numbered from 0)')
        device = devices[index]
    # Jittor's device_id flag can restart Python and replace an explicit CUDA mask.
    os.environ.pop('device_id', None)
    os.environ['CUDA_VISIBLE_DEVICES'] = device


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--dataset', choices=[*paper_settings, 'Patent'], help='training default: GoogleLocal')
    cli.add_argument('--model-config', choices=['example', 'paper'], help='training default: paper')
    cli.add_argument('--data-root', type=Path, default=Path(os.getenv('GRAPH_DATA', workspace / 'data/tgb-seq_processed')))
    cli.add_argument('--seed', type=int, help='training default: 0')
    cli.add_argument('--epochs', type=int, default=100)
    cli.add_argument('--gpu', type=int, help='nvidia-smi index, or zero-based index within CUDA_VISIBLE_DEVICES if set')
    cli.add_argument('--smoke', action='store_true', default=None, help='one epoch, two training batches, 40 validation/test rows')
    cli.add_argument('--checkpoint', type=Path, help='evaluate a saved JittorGeometric state_dict')
    cli.add_argument('--run-dir', type=Path, help='new directory for this run (default: unique directory under runs/)')
    args = cli.parse_args()
    if args.epochs < 1:
        cli.error('--epochs must be positive')
    if args.gpu is not None:
        select_gpu(args.gpu, cli)  # Jittor enumerates CUDA devices at import time.
        print(f"GPU selection: --gpu {args.gpu} -> CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}", flush=True)
    default_runs.mkdir(parents=True, exist_ok=True)
    os.environ['TMPDIR'] = str(default_runs)
sys.path.insert(0, str(repo))
import jittor as jt
import numpy as np
from tqdm import tqdm
from sklearn.metrics import average_precision_score, roc_auc_score
from jittor_geometric.datasets.tgb_seq import TGBSeqDataset
from jittor_geometric.data import TemporalData
from jittor_geometric.nn.models.craft import CRAFT
from jittor_geometric.dataloader.temporal_dataloader import TemporalDataLoader, get_neighbor_sampler
from jittor_geometric.evaluate.evaluators import MRR_Evaluator


class CourseTGBSeqDataset(TGBSeqDataset):
    # Patent uses the same CSV/NPY schema. The local checkout omits it from the name list.
    names = list(dict.fromkeys([*TGBSeqDataset.names, 'Patent']))


def get_history(node_ids, node_interact_times, num_neighbors):
    neighbors, edge_ids, _ = full_neighbor_sampler.get_historical_neighbors_left(
        node_ids, node_interact_times, num_neighbors)
    # The sampler identifies the exact edges but returns float32 dates. Recover their
    # integer timestamps before CRAFT subtracts them. Edge id zero is padding.
    return neighbors, edge_ids, time_by_edge[edge_ids]


# Test function for CRAFT model
def test(loader):
    mrr_eval = MRR_Evaluator()
    model.eval()
    res_list = {}
    ap_list, auc_list = [], []
    reciprocal_rank_sum, ranked_events, positive_collisions = 0., 0, 0
    loader_tqdm = tqdm(loader, ncols=120)
    for _, batch_data in enumerate(loader_tqdm):
        src, dst, t, neg_dst = (jt.array(batch_data.src), jt.array(batch_data.dst),
                                jt.array(batch_data.t), jt.array(batch_data.neg_dst))
        src_neighb_seq, _, src_neighb_interact_times = get_history(
            node_ids=src.numpy(), node_interact_times=t.numpy(), num_neighbors=num_neighbors)
        neighbor_num = (src_neighb_seq != 0).sum(axis=1)
        pos_item = jt.Var(dst)
        neg_item = jt.Var(neg_dst)
        test_dst = jt.cat([pos_item.unsqueeze(1), neg_item.reshape(len(dst), -1)], dim=1)
        dst_last_neighbor, _, dst_last_update_time = get_history(
            node_ids=test_dst.flatten().numpy(),
            node_interact_times=np.repeat(t.numpy(), test_dst.shape[1]), num_neighbors=1)
        dst_last_update_time = np.array(dst_last_update_time).reshape(len(test_dst), -1)
        dst_last_update_time[dst_last_neighbor.reshape(len(test_dst), -1) == 0] = -100000
        dst_last_update_time = jt.Var(dst_last_update_time)
        pos_score, neg_score = model.predict(
            src_neighb_seq=jt.Var(src_neighb_seq),
            src_neighb_seq_len=jt.Var(neighbor_num),
            src_neighb_interact_times=jt.Var(src_neighb_interact_times),
            cur_pred_times=jt.Var(t),
            test_dst=test_dst,
            dst_last_update_times=dst_last_update_time)
        pos_score = pos_score.numpy().reshape(-1)
        neg_score = neg_score.numpy().reshape(len(pos_score), -1)
        if not (np.isfinite(pos_score).all() and np.isfinite(neg_score).all()):
            raise ValueError("Non-finite score while ranking candidates")
        num_neg = neg_score.shape[1]
        if num_neg == 1: # ap
            neg_score = neg_score[:, 0]
            y_true = np.concatenate([np.ones_like(pos_score), np.zeros_like(neg_score)])
            y_score = np.concatenate([pos_score, neg_score])
            ap = average_precision_score(y_true, y_score)
            auc = roc_auc_score(y_true, y_score)
            ap_list.append(ap)
            auc_list.append(auc)
        else: # mrr
            reciprocal_rank_sum += mrr_eval.eval(pos_score, neg_score).sum(dtype=np.float64)
            ranked_events += len(pos_score)
            supplied_negatives = np.asarray(batch_data.neg_dst).reshape(len(pos_score), -1)
            positive_collisions += int((supplied_negatives == dst.numpy()[:, None]).any(axis=1).sum())
    if len(ap_list) > 0:
        res_list['AP'] = np.mean(ap_list)
        res_list['AUC'] = np.mean(auc_list)
    if ranked_events:
        res_list['MRR'] = float(reciprocal_rank_sum / ranked_events)
        res_list['rows_with_positive_in_negatives'] = positive_collisions
    return res_list

# Training function
def train():
    best_ap = 0
    patience = 5
    best_epoch = 0
    train_seconds = 0.
    optimizer_steps = 0
    skipped_cold_batches = 0
    for epoch in range(num_epochs):
        jt.sync_all(True)
        start = perf_counter()
        model.train()
        train_losses = []
        train_idx_data_loader_tqdm = tqdm(train_loader, ncols=120)
        for batch_idx, batch_data in enumerate(train_idx_data_loader_tqdm):
            src, dst, t, neg_dst = batch_data.src, batch_data.dst, batch_data.t, batch_data.neg_dst
            src_neighb_seq, _, src_neighb_interact_times = get_history(
                node_ids=src.numpy(), node_interact_times=t.numpy(), num_neighbors=num_neighbors)
            neighbor_num = (src_neighb_seq != 0).sum(axis=1)
            if neighbor_num.sum() == 0:
                skipped_cold_batches += 1
                continue
            pos_item = jt.Var(dst).unsqueeze(-1)
            neg_item = jt.Var(neg_dst).unsqueeze(-1)
            test_dst = jt.cat([pos_item, neg_item], dim=-1)
            dst_last_neighbor, _, dst_last_update_time = get_history(
                node_ids=test_dst.flatten().numpy(),
                node_interact_times=np.repeat(t.numpy(), test_dst.shape[1]), num_neighbors=1)
            dst_last_update_time = np.array(dst_last_update_time).reshape(len(test_dst), -1)
            dst_last_update_time[dst_last_neighbor.reshape(len(test_dst), -1) == 0] = -100000
            dst_last_update_time = jt.Var(dst_last_update_time)
            loss, predicts, labels = model.calculate_loss(
                src_neighb_seq=jt.Var(src_neighb_seq),
                src_neighb_seq_len=jt.Var(neighbor_num),
                src_neighb_interact_times=jt.Var(src_neighb_interact_times),
                cur_pred_times=jt.Var(t),
                test_dst=test_dst,
                dst_last_update_times=dst_last_update_time)
            optimizer.zero_grad()
            optimizer.step(loss)
            optimizer_steps += 1
            train_losses.append(loss.item())
            train_idx_data_loader_tqdm.set_description(
                f'Epoch: {epoch + 1}, batch {batch_idx + 1}, train loss: {train_losses[-1]}',
                refresh=False)
        train_loss = np.mean(train_losses)
        jt.sync_all(True)
        train_seconds += perf_counter() - start
        if not np.isfinite(train_loss):
            raise ValueError("No finite training loss in this epoch")
        print(f'Epoch: {epoch:03d}, Train Loss: {train_loss:.4f}')
        with jt.no_grad():
            ap = test(val_loader)
        print(f'Epoch: {epoch:03d}, Val: {ap}')
        # save the best model if AP is improved
        if ap['AP'] > best_ap:
            best_ap = ap['AP']
            best_epoch = epoch + 1
            pending = checkpoint.with_suffix('.pending')
            jt.save(model.state_dict(), str(pending))
            pending.replace(checkpoint)
        else:
            patience -= 1
            if patience == 0:
                break
    return dict(train_seconds=train_seconds, epochs_ran=epoch + 1, best_epoch=best_epoch,
                val_ap=float(best_ap), optimizer_steps=optimizer_steps, skipped_cold_batches=skipped_cold_batches)

def load_course_data(name, data_root, run_dir, smoke, seed, batch_size):
    # The native dataset expects NAME_test_ns.npy. Symlinks keep the course data in place.
    local = data_root / name
    inputs = run_dir / 'inputs' / name
    inputs.mkdir(parents=True)
    csv = f'{name}.csv'
    (inputs / csv).symlink_to((local / csv).resolve(strict=True))
    (inputs / f'{name}_test_ns.npy').symlink_to((local / 'test_ns.npy').resolve(strict=True))
    dataset = CourseTGBSeqDataset(root=str(inputs.parent), name=name)
    train_idx, val_idx, test_idx = [np.flatnonzero(mask) for mask in
                                    (dataset.train_mask, dataset.val_mask, dataset.test_mask)]
    counts = [len(train_idx), len(val_idx), len(test_idx)]
    negatives = dataset.test_ns
    if negatives is None or negatives.shape != (len(test_idx), 100):
        raise ValueError(f'Expected {len(test_idx)} rows of 100 fixed test negatives')
    if not dataset.edgelist_df['time'].is_monotonic_increasing:
        raise ValueError('Expected the original chronological CSV order')
    times = dataset.time.astype(np.int32)
    if not np.array_equal(times, dataset.time):
        raise ValueError('Expected integer-second timestamps in the course data')
    # Patent interleaves validation/test queries after the training period. Only
    # select checkpoints with validation labels already available at the first test query.
    first_test_time = int(times[test_idx[0]])
    val_idx = val_idx[times[val_idx] < first_test_time]
    if len(val_idx) == 0 or times[train_idx[-1]] >= times[val_idx[0]]:
        raise ValueError('Expected validation events strictly between training and the first test query')
    split_info = dict(full_split_counts=counts, history_only_events=len(times) - sum(counts),
                      validation_events_before_first_test=len(val_idx), first_test_time=first_test_time)
    if smoke:
        rng = np.random.RandomState(seed)
        if name == 'Patent':
            # Most Patent training sources first appear at the query time. Pick two
            # original batches on which the repository's train() performs an update.
            first_seen = np.full(dataset.num_nodes + 1, np.iinfo(np.int32).max, dtype=np.int32)
            np.minimum.at(first_seen, dataset.src_node_ids, times)
            np.minimum.at(first_seen, dataset.dst_node_ids, times)
            has_history = first_seen[dataset.src_node_ids[train_idx]] < times[train_idx]
            batches = np.unique(np.flatnonzero(has_history) // batch_size)
            chosen = np.sort(rng.choice(batches, size=min(2, len(batches)), replace=False))
            train_idx = np.concatenate([train_idx[b*batch_size:(b+1)*batch_size] for b in chosen])
        else:
            train_idx = np.sort(rng.choice(train_idx, min(2 * batch_size, len(train_idx)), replace=False))
        val_idx, test_idx = val_idx[:40], test_idx[:40]
        negatives = negatives[:len(test_idx)]
    data = TemporalData(src=jt.array(dataset.src_node_ids, dtype='int32'),
                        dst=jt.array(dataset.dst_node_ids, dtype='int32'), t=jt.array(times),
                        edge_ids=np.arange(1, dataset.num_edges + 1, dtype=np.int32),
                        train_mask=train_idx, val_mask=val_idx, test_mask=test_idx)
    return data, negatives, np.r_[np.int32(0), times], split_info


def make_model(config, paper):
    if not paper:
        return CRAFT(**config)
    # The repository's two-layer head passes init= while this Jittor names the
    # argument init_. Use the same native PReLU and initialization during construction.
    from importlib import import_module
    from unittest.mock import patch
    mlp = import_module('jittor_geometric.nn.dense.MLP')
    original = mlp.get_activation

    def activation(name, initial):
        return jt.nn.PReLU(1, initial) if name == 'PReLU' else original(name, initial)

    with patch.object(mlp, 'get_activation', activation):
        return CRAFT(**config)


@contextmanager
def record_gpu_peak(run_dir, result):
    with tempfile.TemporaryFile(mode='w+', dir=run_dir) as samples:
        monitor = subprocess.Popen(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory,gpu_uuid',
                                    '--format=csv,noheader,nounits', '-lms', '250'],
                                   stdout=samples, stderr=subprocess.DEVNULL)
        try:
            yield
        finally:
            monitor.terminate()
            monitor.wait()
        samples.seek(0)
        rows = (line.strip().split(',') for line in samples)
        samples_for_process = ((int(row[1]), row[2].strip()) for row in rows if len(row) == 3
                               and row[0].strip() == str(os.getpid()) and row[1].strip().isdigit())
        result['peak_gpu_mib_sampled'], result['gpu_uuid'] = max(samples_for_process, default=(None, None))


if __name__ == '__main__':
    previous = {}
    if args.checkpoint:
        if not args.checkpoint.is_file():
            cli.error(f'Checkpoint does not exist: {args.checkpoint}')
        saved_metrics = args.checkpoint.resolve().with_name('metrics.json')
        if saved_metrics.is_file():
            previous = json.loads(saved_metrics.read_text())
    for key, default in dict(dataset='GoogleLocal', model_config='paper', seed=0, smoke=False).items():
        value = getattr(args, key)
        if value is None:
            setattr(args, key, previous.get(key, default))
        elif key in previous and value != previous[key]:
            cli.error(f'Checkpoint {key} is {previous[key]!r}, received {value!r}')
    dataset_name = args.dataset
    paper = args.model_config == 'paper'
    # Table 8 has no Patent row. Use the directed non-bipartite WikiLink settings
    # as a declared transfer, keeping the same base CRAFT architecture.
    config_dataset = 'WikiLink' if dataset_name == 'Patent' else dataset_name
    num_neighbors, hidden_dropout, attn_dropout, emb_dropout, num_layers, batch_size = (
        paper_settings[config_dataset] if paper else (30, .1, .1, .1, 2, 200))
    num_epochs = 1 if args.smoke else args.epochs
    label = 'smoke' if args.smoke else 'full'
    if args.run_dir is None:
        run_dir = Path(tempfile.mkdtemp(prefix=f'{dataset_name}-{args.model_config}-{label}-s{args.seed}-', dir=default_runs))
    else:
        run_dir = args.run_dir.resolve()
        run_dir.mkdir(parents=True, exist_ok=False)
    os.environ['TMPDIR'] = str(run_dir)
    checkpoint = (args.checkpoint or run_dir / f'{dataset_name}_CRAFT.pkl').resolve()
    revision = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True, capture_output=True)
    result = dict(dataset=dataset_name, model_config=args.model_config, seed=args.seed, smoke=args.smoke,
                  mode='infer' if args.checkpoint else 'train', checkpoint=str(checkpoint),
                  config_source=f'paper/Table8/{config_dataset}' if paper else 'JittorGeometric/examples/craft_example.py',
                  test_candidates=101, train_seconds=None, max_epochs=num_epochs, patience=5, requested_gpu=args.gpu,
                  jittor_version=jt.__version__, python_version=platform.python_version(),
                  jittor_geometric_revision=revision.stdout.strip() or None)
    print(f'Output: {run_dir}', flush=True)
    with record_gpu_peak(run_dir, result):
        jt.flags.use_cuda = 1
        jt.set_global_seed(args.seed)
        data, test_ns, time_by_edge, split_info = load_course_data(
            dataset_name, args.data_root, run_dir, args.smoke, args.seed, batch_size)
        train_data, val_data, test_data = data.train_val_test_split_w_mask()
        result.update(split_info)
        result['events_used'] = [part.num_events for part in (train_data, val_data, test_data)]
        print(f"Train/val/test events: {result['events_used']}; test candidates: 101", flush=True)
        train_loader = TemporalDataLoader(train_data, batch_size=batch_size, num_neg_sample=1, seed=args.seed, shuffle=True)
        val_ns = np.random.RandomState(1).randint(int(val_data.dst.min()), int(val_data.dst.max()) + 1,
                                                  size=val_data.num_events, dtype=np.int32)
        val_loader = TemporalDataLoader(val_data, batch_size=batch_size, neg_samples=val_ns)
        test_loader = TemporalDataLoader(test_data, batch_size=20, neg_samples=test_ns)
        full_neighbor_sampler = get_neighbor_sampler(data, 'recent', seed=1)
        item_size = int(data.dst_size) if dataset_name in ('GoogleLocal', 'ML-20M', 'Taobao', 'Yelp') else data.max_node_id
        config = dict(n_layers=num_layers, n_heads=2, hidden_size=128 if paper else 64,
                      hidden_dropout_prob=hidden_dropout, attn_dropout_prob=attn_dropout,
                      hidden_act='gelu', layer_norm_eps=1e-12, initializer_range=.02, n_nodes=item_size,
                      max_seq_length=num_neighbors, loss_type='BPR', use_pos=True, input_cat_time_intervals=False,
                      output_cat_time_intervals=True, output_cat_repeat_times=not paper, num_output_layer=2 if paper else 1,
                      emb_dropout_prob=emb_dropout, skip_connection=not paper)
        model = make_model(config, paper)
        model.set_min_idx(int(data.src.min()), int(data.dst.min()))
        if args.checkpoint is None:
            optimizer = jt.nn.Adam(list(model.parameters()), lr=.0001)
            result.update(train())
        weights = jt.load(str(checkpoint))
        if any(k not in weights or tuple(v.shape) != tuple(weights[k].shape) for k, v in model.state_dict().items()):
            raise ValueError('Checkpoint parameters do not match this CRAFT configuration')
        model.load_state_dict(weights)
        jt.sync_all(True)
        start = perf_counter()
        with jt.no_grad():
            test_result = test(test_loader)
        jt.sync_all(True)
        result.update(test_seconds=perf_counter()-start, test_mrr=test_result['MRR'],
                      test_rows_with_positive_in_negatives=test_result['rows_with_positive_in_negatives'],
                      test_mrr_percent=100*test_result['MRR'],
                      model_parameters=config, train_batch_size=batch_size, test_batch_size=20)
    metrics = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)
    pending_metrics = run_dir / 'metrics.pending'
    pending_metrics.write_text(metrics + '\n', encoding='utf-8')
    pending_metrics.replace(run_dir / 'metrics.json')
    print(metrics, flush=True)
