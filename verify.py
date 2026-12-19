"""Check the experiment inventory without requiring any trained weights."""
import argparse
import json
import os
from pathlib import Path
import re

from evaluate import CPU, NEURAL, ROOT, reference_rows
from reproduce import ALL, MAIN


def validate():
    def read(name):
        return json.loads((ROOT / name).read_text(encoding="utf-8"))

    data = read("configs/data.json")
    experiment = read("configs/experiments.json")
    training = read("Models/CRAFT/datasets.json")
    if set(data) != set(ALL) or set(experiment["datasets"]) != set(MAIN) or set(training) != set(MAIN):
        raise ValueError("Unexpected dataset inventory")
    for ds in MAIN:
        if data[ds] != training[ds]:
            raise ValueError(f"Mismatched training manifest for {ds}")
        prior = experiment["datasets"][ds]["prior"]
        if set(prior) != {"beta", "weight", "half_life"} or min(prior.values()) < 0:
            raise ValueError(f"Invalid prior for {ds}")
    expected = {(m, ds) for m in (*CPU, "CRAFT-archive") for ds in ALL}
    expected.update((m, ds) for m in NEURAL for ds in MAIN)
    rows = reference_rows()
    if len(rows) != len(expected) or {(r["method"], r["dataset"]) for r in rows} != expected:
        raise ValueError("Invalid experiment coverage")
    for record in rows:
        ds = record["dataset"]
        if int(record["queries"]) != data[ds]["test"] or not 0 < float(record["mrr_pct"]) <= 100:
            raise ValueError(f"Bad reference record for {ds}")
        if record["method"] in CPU and not re.fullmatch(r"[a-f0-9]{64}", record["rank_sha256"]):
            raise ValueError(f"Missing rank digest for {ds}")
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--data", nargs="*", choices=ALL, metavar="DATASET",
                   help="Validate selected datasets or all eight when no names are supplied")
    args = p.parse_args()
    if args.data_root:
        os.environ["GRAPH_DATA"] = str(args.data_root.resolve())
    print(f"PASS  {validate()} reference metrics and configuration consistency")
    if args.data is not None:
        from Models.CoCitationCount.data import load_events
        for name in args.data or ALL:
            events, q, ns = load_events(name)
            print(f"PASS  {name} with {len(q):,} test queries and {ns.shape[1]} negatives per query")
            del events, q, ns


if __name__ == "__main__":
    main()
