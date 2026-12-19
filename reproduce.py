"""Run the six-method study, or the CPU baselines on all eight datasets."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from evaluate import CPU, NEURAL, ROOT, reference_rows, training_dir

MAIN = ("Taobao", "Yelp", "YouTube", "Patent")
ALL = MAIN + ("GoogleLocal", "ML-20M", "Flickr", "WikiLink")


def jobs(suite, datasets):
    for ds in datasets:
        if suite in ("main", "cpu"):
            for method in CPU:
                yield method, ds, ["evaluate.py", method, ds, "--strict"]
        if suite in ("main", "neural"):
            yield "CRAFT", ds, ["run.py", "CRAFT", ds]
            yield "CoCRAFT-frozen", ds, ["run.py", "CoCRAFT", ds]
            yield "CoCRAFT-scratch", ds, ["run.py", "CoCRAFT", ds, "--scratch"]


def summarize(method, dataset, reference):
    import numpy as np
    from Models.CRAFT.data import check, sha

    if method in CPU:
        d = ROOT / "runs/eval" / method / dataset / "full"
    else:
        d = training_dir(method, dataset)
    record = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    with np.load(d / "ranks.npz", allow_pickle=False) as z:
        ranks = z["twice_rank"]
    check(ranks.shape == (int(reference["queries"]),) and 2 <= ranks.min() and ranks.max() <= 202,
          f"Invalid full-test ranks in {d}")
    mrr = float((2.0 / ranks).mean() * 100)
    check(abs(mrr - record["mrr_pct"]) < 1e-9, f"MRR mismatch in {d}")
    if method in NEURAL:
        check(sha(d / "ranks.npz") == record["ranks_sha256"], f"Rank file changed in {d}")
    else:
        check(record["rank_match"], f"CPU ranks differ from the reference in {d}")
    expected = float(reference["mrr_pct"])
    return dict(method=method, dataset=dataset, queries=len(ranks), mrr_pct=mrr,
                reference_mrr_pct=expected, delta_pp=mrr - expected,
                train_s=record.get("train_seconds", 0),
                additional_training_s=record.get("additional_training_seconds"),
                pretest_history_s=record.get("pretest_history_s"), selection_s=record.get("selection_seconds"),
                inference_s=record.get("test_seconds", record.get("inference_s")),
                peak_gpu_mib=record.get("peak_gpu_mib", 0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=("main", "cpu", "neural"))
    p.add_argument("--datasets", nargs="+", choices=ALL)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--dry-run", action="store_true", help="Show commands without training or testing")
    args = p.parse_args()
    datasets = list(dict.fromkeys(args.datasets or (ALL if args.suite == "cpu" else MAIN)))
    if args.suite != "cpu" and not set(datasets).issubset(MAIN):
        p.error("Train on Taobao, Yelp, YouTube or Patent. For other datasets use cpu or scripts/archive.")
    if args.data_root:
        os.environ["GRAPH_DATA"] = str(args.data_root.resolve())
    reference = {(r["method"], r["dataset"]): r for r in reference_rows()}
    dest = ROOT / "runs" / ("summary-" + args.suite + "-" + "-".join(datasets) + ".csv")
    records = []
    for method, ds, cmd in jobs(args.suite, datasets):
        print("python", *cmd, flush=True)
        if args.dry_run:
            continue
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
        records.append(summarize(method, ds, reference[method, ds]))
        dest.parent.mkdir(exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        tmp.replace(dest)
    if records:
        print(f"Checked {len(records)} runs in {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
