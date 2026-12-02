"""Draw a small smoke split from the frozen subset: whole cases, stratified by category.

Smoke tune cases come from the frozen tune split and smoke test cases from the frozen test
split, so every smoke question is also in the full run. Stage 2 can therefore reuse the smoke
answers (same question, setup and model) instead of asking the model again.

  python -m mverify.bench.smoke_split --data-dir DATA --split-file splits/cab_subset.json \
      --out splits/cab_smoke.json --tune 40 --test 100
"""
from __future__ import annotations

import argparse
import json
import os

from .common import load_metadata, rows_in_split
from .subset import make_subset


def make_smoke(rows: list[dict], split: dict, n_tune: int, n_test: int, seed: int = 7) -> dict:
    tune = make_subset(rows_in_split(rows, split, "tune"), n_test=0, n_tune=n_tune, seed=seed)["tune"]
    test = make_subset(rows_in_split(rows, split, "test"), n_test=n_test, n_tune=0, seed=seed)["test"]
    return {"seed": seed, "parent_seed": split.get("seed"), "smoke": True, "tune": tune, "test": test}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split-file", required=True, help="the frozen full subset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tune", type=int, default=40)
    ap.add_argument("--test", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    s = make_smoke(load_metadata(a.data_dir), json.load(open(a.split_file)), a.tune, a.test, a.seed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(s, f, indent=1)
    print(f"smoke tune {s['tune']['n_questions']} q / {len(s['tune']['case_ids'])} cases; "
          f"test {s['test']['n_questions']} q / {len(s['test']['case_ids'])} cases -> {a.out}")


if __name__ == "__main__":
    main()
