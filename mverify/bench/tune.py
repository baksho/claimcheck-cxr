"""Pick the verifier's Policy on the TUNING split only (never on test).

Grid over the classifier margin and vote fraction. Pre-registered selection rule: maximise
selective accuracy of C[mid] subject to coverage >= --min-coverage; ties go to higher coverage.
Writes the chosen Policy as JSON for `verify_runs --policy`.

  python -m mverify.bench.tune --data-dir DATA --run runs/A_tune.jsonl --ensemble independent \
      --out results/policy.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from dataclasses import asdict

from .common import load_metadata, qid, read_jsonl
from .decide import decide
from .analyze import summary

GRID = {"margin": [0.05, 0.10, 0.15, 0.20], "min_vote_frac": [0.5, 0.75, 1.0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ensemble", choices=["full", "independent"], default="independent")
    ap.add_argument("--policy", default="mid")
    ap.add_argument("--min-coverage", type=float, default=0.70)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    from ..specialists import set_ensemble
    from ..verify import Policy
    from .verify_runs import verify_row
    set_ensemble(independent=a.ensemble == "independent")
    rows = {qid(r): r for r in load_metadata(a.data_dir)}
    runs = sorted(({r["question_id"]: r for r in read_jsonl(a.run)}).values(), key=lambda r: r["case_id"])
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    decisions = {i: [] for i in range(len(combos))}
    for r in runs:                       # outer loop over questions keeps the image cache warm
        for i, kw in enumerate(combos):
            ver = verify_row(rows[r["question_id"]], r["images"], Policy(**kw))
            decisions[i].append(decide(r, ver, a.policy))
    table = []
    for i, kw in enumerate(combos):
        s = summary(decisions[i])
        counts = {}
        for d in decisions[i]:
            counts[d["status"]] = counts.get(d["status"], 0) + 1
        table.append({**kw, **{k: s[k] for k in ("accuracy", "coverage", "selective_accuracy")},
                      "status_counts": counts})
        sel = s["selective_accuracy"]
        print(f"{kw}  cov {s['coverage']:.3f}  sel {'n/a' if sel is None else f'{sel:.3f}'}  verdicts {counts}")
    ok = [t for t in table if t["coverage"] >= a.min_coverage] or table
    flat = len({(t["coverage"], t["selective_accuracy"]) for t in table}) == 1
    if flat:
        print("WARNING: every grid point gives the same coverage and accuracy on the tuning questions, so the "
              "choice below is a tie-break, not evidence. Check the verdict counts above.")
    best = max(ok, key=lambda t: (t["selective_accuracy"] or 0, t["coverage"]))
    pol = asdict(Policy(margin=best["margin"], min_vote_frac=best["min_vote_frac"]))
    with open(a.out, "w") as f:
        json.dump({"policy": pol, "chosen": best, "grid": table, "rule":
                   f"max selective accuracy of C[{a.policy}] s.t. coverage >= {a.min_coverage}",
                   "ensemble": a.ensemble, "n_tune_questions": len(runs), "grid_is_flat": flat}, f, indent=1, default=list)
    print("chosen:", best)


if __name__ == "__main__":
    main()
