"""Train and test CRAFT on the course datasets and collect the results."""

import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile


BASELINE_DIR = Path(__file__).resolve().parent
DATASETS = ("ML-20M", "GoogleLocal", "YouTube", "Flickr", "Patent", "Taobao", "Yelp", "WikiLink")
FIELDS = ("dataset", "seed", "model_config", "smoke", "test_events", "test_candidates",
          "test_mrr", "test_mrr_percent", "train_seconds", "test_seconds",
          "peak_gpu_mib_sampled", "epochs_ran", "best_epoch", "checkpoint")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--model-config", choices=["paper", "example"], default="paper")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--gpu", type=int, help="nvidia-smi index, or zero-based index within CUDA_VISIBLE_DEVICES if set")
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("GRAPH_DATA", BASELINE_DIR.parents[1] / "data/tgb-seq_processed")))
    parser.add_argument("--smoke", action="store_true", help="run two training batches per dataset")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be a non-negative integer")
    datasets = list(dict.fromkeys(args.datasets))
    seeds = list(dict.fromkeys(args.seeds))
    root = BASELINE_DIR.parents[1] / "runs/archive"
    root.mkdir(parents=True, exist_ok=True)
    label = "smoke" if args.smoke else "full"
    group = Path(tempfile.mkdtemp(prefix=f"baseline-{args.model_config}-{label}-", dir=root))
    print(f"Experiment directory: {group}", flush=True)

    scores = {name: [] for name in datasets}
    with (group / "results.csv").open("x", newline="", encoding="utf-8") as results:
        writer = csv.DictWriter(results, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        results.flush()
        for dataset in datasets:
            for seed in seeds:
                name = f"{dataset}-seed{seed}"
                run = group / name
                log = group / f"{name}.log"
                cmd = [sys.executable, "-B", "-u", str(BASELINE_DIR / "craft_baseline.py"),
                       "--dataset", dataset, "--model-config", args.model_config,
                       "--seed", str(seed), "--epochs", str(args.epochs), "--run-dir", str(run),
                       "--data-root", str(args.data_root.resolve())]
                if args.gpu is not None:
                    cmd.extend(["--gpu", str(args.gpu)])
                if args.smoke:
                    cmd.append("--smoke")
                print(f"{dataset} seed {seed} -> {log}", flush=True)
                with log.open("x", encoding="utf-8") as output:
                    env = dict(os.environ, TMPDIR=str(group), PYTHONDONTWRITEBYTECODE="1")
                    child = subprocess.run(cmd, stdout=output, stderr=subprocess.STDOUT, env=env)
                if child.returncode:
                    raise SystemExit(f"{dataset} training or testing failed ({child.returncode}). See {log}")
                record = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
                record["test_events"] = record["events_used"][2]
                record["checkpoint"] = str(Path(record["checkpoint"]).relative_to(group))
                writer.writerow(record)
                results.flush()
                scores[dataset].append(record["test_mrr_percent"])
                print(f"{dataset} seed {seed}: Test MRR {record['test_mrr_percent']:.4f}%", flush=True)

    if len(seeds) > 1:
        with (group / "mrr_by_dataset.csv").open("x", newline="", encoding="utf-8") as out:
            writer = csv.writer(out)
            writer.writerow(("dataset", "runs", "mean_test_mrr_percent", "sample_std_percent"))
            for dataset, values in scores.items():
                writer.writerow((dataset, len(values), statistics.mean(values), statistics.stdev(values)))
    print(f"Results: {group / 'results.csv'}", flush=True)


if __name__ == "__main__":
    main()
