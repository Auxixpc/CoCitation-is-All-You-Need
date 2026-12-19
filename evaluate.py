"""Evaluate a CPU model or a locally trained neural model on official candidates."""
import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path
from time import perf_counter

from run import ROOT, windows_setup

SEED = 732106
CPU = ("EdgeBank", "CoCitationMemory", "CoCitationCount")
NEURAL = ("CRAFT", "CoCRAFT-frozen", "CoCRAFT-scratch")
METHODS = CPU + NEURAL


def reference_rows():
    with (ROOT / "configs/expected.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def training_dir(method, dataset):
    base = Path(os.environ["GRAPH_RESULTS"])
    folder = {"CRAFT": "fresh/CRAFT", "CoCRAFT-frozen": "fresh/CoCRAFT",
              "CoCRAFT-scratch": "scratch/CoCRAFT"}[method]
    return base / folder / dataset


def training_command(method, dataset):
    if method == "CoCRAFT-scratch":
        return f"python run.py CoCRAFT {dataset} --scratch"
    if method == "CoCRAFT-frozen":
        return f"python run.py CRAFT {dataset} then python run.py CoCRAFT {dataset}"
    return f"python run.py CRAFT {dataset}"


def twice_rank(scores, pos):
    import numpy as np
    if not np.isfinite(scores).all() or scores.shape != (len(pos), 101):
        raise ValueError("Invalid predictions")
    truth = scores[np.arange(len(pos)), pos, None]
    # Average the tied ranks. Multiplying by two avoids rounding half-integers.
    return 1 + 2 * (scores > truth).sum(1) + (scores == truth).sum(1)


def peak_rss_mib():
    if os.name == "nt":
        from scripts.memory_win import memory
        return memory()["peak_rss"] / 2**20
    import resource
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (2**20 if sys.platform == "darwin" else 1024)


def cpu_scorer(method, name, events, meta):
    from Models.CRAFT.data import check
    k = 90 if name in ("YouTube", "Flickr") else 60
    stop = int(events[2].searchsorted(meta["first_test"], side="left"))
    check(stop == meta["train"] + meta["dev"] + meta["history"], "Unexpected split")
    if method == "EdgeBank":
        from Models.EdgeBank.model import EdgeBank, ChronologicalReplay
        start = perf_counter()
        bank = EdgeBank()
        for i in range(0, stop, 65536):
            bank.observe(*events[:, i:min(i + 65536, stop)])
        model = ChronologicalReplay(bank, *events[:, stop:], initial_events=stop)
    else:
        if method == "CoCitationMemory":
            from scripts.benchmark.normalized import NormalizedReplay as Replay, native
        else:
            from Models.CoCitationCount.model import CoCitationCount as Replay, native
        native()
        start = perf_counter()
        model = Replay(events, stop, k, 12)
    return model, perf_counter() - start


def load_neural(entry):
    import numpy as np
    from Models.CRAFT.data import read, check, sha, gpu
    method, ds = entry["method"], entry["dataset"]
    directory = training_dir(method, ds)
    lock = read(directory / "frozen.json")
    prior = None
    if method == "CoCRAFT-frozen":
        check(sha(directory / "validation.json") == lock["validation_sha256"],
              "Validation grid changed after selection")
        prior = lock["variants"][lock["selected"]]["params"]
        lock = lock["base"]
        directory = training_dir("CRAFT", ds)
        check(lock == read(directory / "frozen.json"), "Frozen configuration refers to another CRAFT run")
    elif method == "CoCRAFT-scratch":
        prior = lock["prior"]
    weights = directory / lock["checkpoint"]
    cfg = lock["params"]
    check(sha(weights) == lock["sha256"], "Local checkpoint checksum mismatch")
    entry["sha256"] = lock["sha256"]
    jt = gpu()
    from Models.CRAFT import experiment as base
    if prior is None:
        net = base.build(cfg)
    else:
        from Models.CoCRAFT.scratch import build
        net = build(cfg)
    with np.load(weights, allow_pickle=False) as state:
        base.load(net, state)
    jt.sync_all(True)
    jt.gc()
    base.reset_peak()
    return net, cfg, prior


def replay(entry, events, rows, ns, meta, profile=False):
    from contextlib import nullcontext
    import numpy as np
    from Models.CRAFT.data import check
    method, ds = entry["method"], entry["dataset"]
    cpu = method in CPU
    model = graph = None
    init_s = None
    if cpu:
        ns = np.array(ns, copy=True)
        model, init_s = cpu_scorer(method, ds, events, meta)
        context, batch = nullcontext(), 1024
    else:
        net, cfg, prior = load_neural(entry)
        import jittor as jt
        from Models.CRAFT import experiment as base
        context, batch = jt.no_grad(), 256
        width, cap = cfg["max_seq_length"], cfg["n_nodes"]
    rng = np.random.RandomState(SEED)
    ranks = np.empty(len(rows), dtype="u1")
    extra = {}
    if profile:
        from scripts.benchmark.rss import InferenceMemory
        probe = InferenceMemory()
        probe.start()
    start = perf_counter()
    try:
        if not cpu:
            if prior is None:
                hist = np.empty((len(rows), width), dtype="i")
                candidates = np.column_stack((events[1, rows], np.asarray(ns, dtype="i")))
                last = np.empty_like(candidates)
                base.history(events, rows, candidates, width, hist, last)
                check((last < events[2, rows, None]).all(), "History includes query")
            else:
                from Models.CoCRAFT.stream import Stream
                from Models.CoCRAFT.model import Candidates
                graph = Stream(events, width)
        with context:
            for i in range(0, len(rows), batch):
                sl = slice(i, i + batch)
                idx = rows[sl]
                c = np.column_stack((events[1, idx], ns[sl])).astype("i", copy=False)
                perm = rng.random_sample(c.shape).argsort(axis=1)
                ids = np.take_along_axis(c, perm, axis=1)
                if cpu:
                    scores = model.predict(events[0, idx], events[2, idx], ids)
                elif graph is not None:
                    inputs, terms = graph.query(idx, ids)
                    scores = Candidates(net, inputs, terms).score(**prior).numpy()
                else:
                    inputs = dict(h=base.map_unseen(hist[sl], cap), c=base.map_unseen(ids, cap),
                                  t=events[2, idx], last=np.take_along_axis(last[sl], perm, axis=1))
                    scores = base.finite_score(net, inputs)
                ranks[sl] = twice_rank(scores, perm.argmin(1))
                if i % 131072 == 0:
                    print(method, ds, i + len(idx), "/", len(rows), flush=True)
        if not cpu:
            jt.sync_all(True)
        elapsed = perf_counter() - start
    finally:
        if profile:
            extra = probe.finish()
        for obj in (model, graph):
            if hasattr(obj, "close"):
                obj.close()
    return ranks, dict(batch_size=batch, pretest_history_s=init_s, inference_s=elapsed,
                       process_peak_rss_mib=peak_rss_mib(),
                       cuda_mib=0 if cpu else base.peak_mib(), **extra)


def main():
    rows = reference_rows()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=METHODS)
    p.add_argument("dataset", choices=sorted({x["dataset"] for x in rows}))
    p.add_argument("--data-root", type=Path, help="Parent of the eight dataset folders")
    p.add_argument("--limit", type=int, help="First N queries only, for a smoke test")
    p.add_argument("--strict", action="store_true", help="Compare CPU rank digest or local training ranks")
    p.add_argument("--profile-rss", action="store_true", help="Sample inference RSS on Windows")
    args = p.parse_args()
    if args.profile_rss and os.name != "nt":
        p.error("--profile-rss requires Windows")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    method, ds = args.method, args.dataset
    entry = next((r for r in rows if (r["method"], r["dataset"]) == (method, ds)), None)
    if not entry:
        p.error("Local neural training supports Taobao, Yelp, YouTube and Patent. See README.md.")
    if method in NEURAL:
        local = training_dir(method, ds)
        if not (local / "frozen.json").is_file():
            p.error(f"Train this model first. Run {training_command(method, ds)}")
        if args.strict and not (local / "ranks.npz").is_file():
            p.error("The local training run must finish its test before using --strict")
    if args.strict and method in CPU and args.limit is not None:
        p.error("CPU checks use the full-test digest. Omit --limit or --strict.")
    windows_setup()
    if args.data_root:
        os.environ["GRAPH_DATA"] = str(args.data_root.resolve())
    import numpy as np
    from Models.CRAFT.data import arrays, check, write, folder
    from Models.CoCitationCount.data import DATA, load_events
    if not folder(ds).is_dir():
        p.error(f"Missing {folder(ds)}. See data/README.md or use --data-root.")
    events, queries, ns = load_events(ds)
    selected = queries[:args.limit]
    full = len(selected) == len(queries)
    ranks, stats = replay(entry, events, selected, ns[:len(selected)], DATA[ds], args.profile_rss)
    check(2 <= ranks.min() and ranks.max() <= 202, "Invalid ranks")
    stats.update(method=method, dataset=ds, queries=len(ranks), full_test=full, candidates=101,
                 shuffle_seed=SEED, weight_sha256=entry.get("sha256"),
                 mrr_pct=float((2.0 / ranks).mean() * 100),
                 rank_digest=hashlib.sha256(ranks).hexdigest())
    if full:
        stats["reference_mrr_pct"] = float(entry["mrr_pct"])
        stats["delta_pp"] = stats["mrr_pct"] - stats["reference_mrr_pct"]
    if method in CPU and full:
        stats["rank_match"] = stats["rank_digest"] == entry["rank_sha256"]
    elif method in NEURAL and (local / "ranks.npz").is_file():
        with np.load(local / "ranks.npz", allow_pickle=False) as z:
            ref = z["twice_rank"][:len(ranks)]
        stats["rank_mismatches"] = int(np.count_nonzero(ref != ranks))
        stats["rank_match"] = stats["rank_mismatches"] == 0
    out = ROOT / "runs/eval" / method / ds / ("full" if full else f"first-{len(ranks)}")
    arrays(out / "ranks.npz", twice_rank=ranks)
    write(out / "metrics.json", stats)
    print(f"{method} {ds} {'FULL' if full else 'SMOKE'} MRR={stats['mrr_pct']:.6f}% "
          f"rank_match={stats.get('rank_match', 'n/a')} -> {out.relative_to(ROOT)}")
    if args.strict and not stats.get("rank_match"):
        raise SystemExit("Ranking check failed. See the saved metrics.")


if __name__ == "__main__":
    main()
