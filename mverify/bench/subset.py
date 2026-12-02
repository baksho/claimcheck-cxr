"""Freeze a case-level, category-stratified subset of ChestAgentBench.

Whole cases go to one split only (questions on one case share images, so splitting a case
would leak). Cases are stratified by their primary category (the most common first-listed
category among the case's questions); each stratum gets a share of the question budget
proportional to its share of the full benchmark. Tuning cases are drawn first, then test.

  python -m mverify.bench.subset --data-dir DATA --out splits/cab_subset.json --test 1000 --tune 200
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict

from .common import load_metadata, categories, qid


def primary_category(qrows: list[dict]) -> str:
    firsts = [(categories(r) or ["unknown"])[0] for r in qrows]
    return Counter(firsts).most_common(1)[0][0]


def make_subset(rows: list[dict], n_test: int, n_tune: int, seed: int = 42) -> dict:
    by_case = defaultdict(list)
    for r in rows:
        by_case[str(r["case_id"])].append(r)
    strata = defaultdict(list)
    for cid, qr in by_case.items():
        strata[primary_category(qr)].append(cid)
    total_q = len(rows)
    rng = random.Random(seed)
    for k in sorted(strata):
        strata[k].sort()
        rng.shuffle(strata[k])

    used, out = set(), {}
    for name, budget in (("tune", n_tune), ("test", n_test)):
        chosen = []
        for k in sorted(strata):
            share = sum(len(by_case[c]) for c in strata[k]) / total_q
            target, got = round(budget * share), 0
            for cid in strata[k]:
                if got >= target:
                    break
                if cid in used:
                    continue
                n = len(by_case[cid])
                if got + n > target * 1.15 and got > 0:      # avoid overshooting with a big case
                    continue
                chosen.append(cid); used.add(cid); got += n
        qids = [qid(r) for c in sorted(chosen) for r in by_case[c]]
        out[name] = {"case_ids": sorted(chosen), "question_ids": qids, "n_questions": len(qids),
                     "by_category": dict(Counter(primary_category(by_case[c]) for c in chosen))}
    return {"seed": seed, "n_questions_total": total_q, "n_cases_total": len(by_case),
            "strata_full": {k: sum(len(by_case[c]) for c in v) for k, v in sorted(strata.items())},
            **out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", type=int, default=1000)
    ap.add_argument("--tune", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    s = make_subset(load_metadata(a.data_dir), a.test, a.tune, a.seed)
    with open(a.out, "w") as f:
        json.dump(s, f, indent=1)
    print(f"tune {s['tune']['n_questions']} q / {len(s['tune']['case_ids'])} cases; "
          f"test {s['test']['n_questions']} q / {len(s['test']['case_ids'])} cases -> {a.out}")


if __name__ == "__main__":
    main()
