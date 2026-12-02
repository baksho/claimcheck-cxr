"""Metrics for setups A, B, C (and B+C) with case-clustered bootstrap CIs.

  accuracy            correct forced answers / all questions (unparsed answers count as wrong)
  coverage            answered / all
  selective accuracy  correct among answered
  abstention precision  share of abstained questions whose forced answer was wrong; compared
                      with random abstention at the same coverage, whose expected precision
                      equals the setup's overall error rate
  AURC                area under the risk-coverage curve built from the verifier score
                      (lower is better), vs the same curve with random order

  python -m mverify.bench.analyze --run-a runs/A_test.jsonl --run-b runs/B_test.jsonl \
      --ver-full runs/V_full_A_test.jsonl --ver-indep runs/V_indep_A_test.jsonl \
      --ver-b runs/V_indep_B_test.jsonl --out results/results.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict

import numpy as np

from .common import read_jsonl
from .decide import decide, decide_a, decide_b, rank_score, POLICIES


def _latest(path):
    return {r["question_id"]: r for r in read_jsonl(path)} if path else {}


def summary(ds: list[dict]) -> dict:
    n = len(ds)
    if n == 0:
        return {"n": 0}
    ans = [d for d in ds if d["answered"]]
    acc = sum(d["correct"] for d in ds) / n
    cov = len(ans) / n
    sel = (sum(d["correct"] for d in ans) / len(ans)) if ans else float("nan")
    abst = [d for d in ds if not d["answered"]]
    prec = (sum(not d["correct"] for d in abst) / len(abst)) if abst else float("nan")
    return {"n": n, "accuracy": acc, "coverage": cov, "selective_accuracy": sel,
            "n_abstained": len(abst), "abstention_precision": prec,
            "random_abstention_precision": 1 - acc, "status_counts": _counts(ds)}


def _counts(ds):
    c = defaultdict(int)
    for d in ds:
        c[d["status"]] += 1
    return dict(c)


def bootstrap(ds: list[dict], cases: list[str], keys=("accuracy", "coverage", "selective_accuracy"),
              reps: int = 1000, seed: int = 0) -> dict:
    by = defaultdict(list)
    for d, c in zip(ds, cases):
        by[c].append(d)
    ids = sorted(by)
    rng = random.Random(seed)
    vals = defaultdict(list)
    for _ in range(reps):
        sample = [d for c in (rng.choice(ids) for _ in ids) for d in by[c]]
        s = summary(sample)
        for k in keys:
            if not np.isnan(s[k]):
                vals[k].append(s[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items() if v}


def paired_diff_ci(da, db, cases, key="selective_accuracy", reps=1000, seed=0):
    """CI of summary(db)[key] - summary(da)[key], resampling cases jointly."""
    by = defaultdict(list)
    for x, y, c in zip(da, db, cases):
        by[c].append((x, y))
    ids, rng, diffs = sorted(by), random.Random(seed), []
    for _ in range(reps):
        pairs = [p for c in (rng.choice(ids) for _ in ids) for p in by[c]]
        a, b = summary([p[0] for p in pairs])[key], summary([p[1] for p in pairs])[key]
        if not (np.isnan(a) or np.isnan(b)):
            diffs.append(b - a)
    if not diffs:
        return None
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def risk_coverage(ds: list[dict], order_key=rank_score) -> list[list[float]]:
    """Answer questions in order of decreasing score; return [coverage, risk] points."""
    order = sorted(ds, key=lambda d: -order_key(d))
    pts, wrong = [], 0
    for i, d in enumerate(order, 1):
        wrong += not d["correct"]
        pts.append([i / len(order), wrong / i])
    return pts


def aurc(pts):
    return float(np.mean([r for _, r in pts])) if pts else float("nan")


def _thin(pts, k=60):
    if len(pts) <= k:
        return pts
    idx = np.linspace(0, len(pts) - 1, k).round().astype(int)
    return [[round(pts[i][0], 4), round(pts[i][1], 4)] for i in idx]


def analyze(run_a, run_b=None, vers=None, ver_b=None, policy_main="mid") -> dict:
    vers = vers or {}
    qids = sorted(run_a)
    cases = [run_a[q]["case_id"] for q in qids]
    cats = [(run_a[q].get("categories") or ["unknown"]) for q in qids]
    setups = {"A: MedRAX": [decide_a(run_a[q]) for q in qids]}
    always_b = [{"answered": True, "letter": "B", "correct": run_a[q]["answer"] == "B", "status": "-",
                 "score": None} for q in qids]
    setups["Always B (prior)"] = always_b
    if run_b:
        setups["B: MedRAX self-verify"] = [decide_b(run_b[q]) if q in run_b else
                                           {"answered": False, "letter": "", "correct": False,
                                            "status": "missing", "score": None} for q in qids]
    for name, V in vers.items():
        for pol in POLICIES:
            setups[f"C[{name}/{pol}]: MedRAX + verifier"] = [decide(run_a[q], V.get(q), pol) for q in qids]
    if run_b and ver_b:
        setups[f"B+C[{policy_main}]"] = [decide(run_b[q], ver_b.get(q), policy_main, combine_with_b=True)
                                         if q in run_b else {"answered": False, "letter": "", "correct": False,
                                                             "status": "missing", "score": None} for q in qids]

    out = {"n_questions": len(qids), "n_cases": len(set(cases)), "setups": {}, "per_category": {},
           "risk_coverage": {}, "verifier_coverage": {}}
    for name, ds in setups.items():
        s = summary(ds)
        s["ci95"] = bootstrap(ds, cases)
        out["setups"][name] = s
    # paired difference vs A on selective accuracy (does abstaining remove wrong answers?)
    base = setups["A: MedRAX"]
    for name, ds in setups.items():
        if name.startswith(("B", "C")):
            out["setups"][name]["delta_selective_vs_A_ci95"] = paired_diff_ci(base, ds, cases)

    for name, V in vers.items():
        ds = setups[f"C[{name}/{policy_main}]: MedRAX + verifier"]
        pts = risk_coverage(ds)
        out["risk_coverage"][name] = {"curve": _thin(pts), "aurc": aurc(pts),
                                      "aurc_random": 1 - summary(ds)["accuracy"]}
        st = defaultdict(int)
        for d in ds:
            st[d["status"]] += 1
        out["verifier_coverage"][name] = {k: v / len(ds) for k, v in st.items()}

    allcats = sorted({c for cs in cats for c in cs})
    for c in allcats:
        idx = [i for i, cs in enumerate(cats) if c in cs]
        out["per_category"][c] = {name: {k: summary([ds[i] for i in idx])[k]
                                         for k in ("n", "accuracy", "coverage", "selective_accuracy")}
                                  for name, ds in setups.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-a", required=True)
    ap.add_argument("--run-b")
    ap.add_argument("--ver-full")
    ap.add_argument("--ver-indep")
    ap.add_argument("--ver-b", help="verifier run over B's answers (for B+C)")
    ap.add_argument("--policy", default="mid", choices=list(POLICIES))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    vers = {k: _latest(p) for k, p in (("full", a.ver_full), ("independent", a.ver_indep)) if p}
    res = analyze(_latest(a.run_a), _latest(a.run_b), vers, _latest(a.ver_b), a.policy)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    for name, s in res["setups"].items():
        print(f"{name:45s} acc {s['accuracy']:.3f}  cov {s['coverage']:.3f}  sel {s['selective_accuracy']:.3f}")


if __name__ == "__main__":
    main()
