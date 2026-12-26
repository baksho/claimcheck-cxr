"""Option audit: is the verifier informative about which option is correct, whatever the agent chose?

The benchmark pipeline verifies *every* option A-F of every question (`verify_runs`). Together with the
gold answers this answers a question that does not depend on the backbone at all:

  * P(option is correct | verdict): VERIFIED, UNCERTAIN, CONFLICT, UNVERIFIABLE, against the base rate
    (one correct option in six);
  * AUROC of the support score for "correct option" vs "incorrect option";
  * a verifier-only answer: take the option if it is the only VERIFIED one;
  * how often the verifier confirms the gold option, contradicts it, or confirms several options at once.

An informative verifier gives P(correct | VERIFIED) well above the base rate, P(correct | CONFLICT) well
below it, and an AUROC above 0.5. Intervals: 95% percentile bootstrap over whole cases (questions on one case
share images and are not independent).

  python -m mverify.bench.option_audit --run runs/A_test.jsonl --ver runs/V_independent_A_test.jsonl \
      --out results/option_audit_independent.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

CODES = {"UNVERIFIABLE": 0, "UNCERTAIN": 1, "VERIFIED": 2, "CONFLICT": 3}
NAMES = {v: k for k, v in CODES.items()}
PAD = -1


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_arrays(runs: list[dict], vers: list[dict]):
    """Per-question arrays: status codes S (Q,K), correct flags Y (Q,K), support scores X (Q,K), case ids."""
    gold = {r["question_id"]: (r["case_id"], r["answer"]) for r in runs}
    qs = []
    for v in vers:
        if v["question_id"] not in gold:
            continue
        case, ans = gold[v["question_id"]]
        letters = sorted(v["options"])
        qs.append((case, ans, letters, v["options"]))
    if not qs:
        raise ValueError("no question appears in both the run file and the verification file")
    K = max(len(q[2]) for q in qs)
    S = np.full((len(qs), K), PAD, dtype=int)
    Y = np.zeros((len(qs), K), dtype=bool)
    X = np.full((len(qs), K), np.nan)
    cases = []
    for i, (case, ans, letters, opts) in enumerate(qs):
        cases.append(case)
        for j, L in enumerate(letters):
            o = opts[L]
            S[i, j] = CODES[o["status"]]
            Y[i, j] = (L == ans)
            if o.get("score") is not None:
                X[i, j] = float(o["score"])
    return S, Y, X, np.array(cases)


def _avg_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x))
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Probability that a random correct option has a higher score than a random incorrect one (ties 1/2)."""
    labels = labels.astype(bool)
    n1, n0 = int(labels.sum()), int((~labels).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _avg_ranks(scores)
    return float((r[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def stats(S: np.ndarray, Y: np.ndarray, X: np.ndarray) -> dict:
    valid = S != PAD
    out = {"n_questions": int(len(S)), "n_options": int(valid.sum()),
           "base_rate": float(Y[valid].mean()) if valid.any() else float("nan")}
    for c, name in NAMES.items():
        m = S == c
        n = int(m.sum())
        out[f"n_{name}"] = n
        out[f"p_correct_{name}"] = float((Y & m).sum() / n) if n else float("nan")
    out["verified_minus_conflict"] = out["p_correct_VERIFIED"] - out["p_correct_CONFLICT"]
    ok = valid & ~np.isnan(X)
    out["auroc"] = auroc(X[ok], Y[ok])
    out["n_scored_options"] = int(ok.sum())
    # verifier-only answer: the option is chosen when it is the only VERIFIED one
    nv = (S == CODES["VERIFIED"]).sum(1)
    single = nv == 1
    hit = (Y & (S == CODES["VERIFIED"])).sum(1)
    out["pick_coverage"] = float(single.mean())
    out["pick_accuracy"] = float(hit[single].mean()) if single.any() else float("nan")
    out["n_picked"] = int(single.sum())
    # what the verifier says about the gold option, per question
    g = np.where(Y, S, PAD).max(1)          # status code of the gold option (exactly one per question)
    for c, name in NAMES.items():
        out[f"gold_{name}"] = float((g == c).mean())
    gv = g == CODES["VERIFIED"]
    out["gold_verified_with_other_verified"] = float((nv[gv] > 1).mean()) if gv.any() else float("nan")
    out["questions_with_2plus_verified"] = float((nv > 1).mean())
    return out


KEYS_WITH_CI = ["p_correct_VERIFIED", "p_correct_UNCERTAIN", "p_correct_CONFLICT", "p_correct_UNVERIFIABLE",
                "verified_minus_conflict", "auroc", "pick_coverage", "pick_accuracy",
                "gold_VERIFIED", "gold_CONFLICT", "gold_UNCERTAIN", "gold_UNVERIFIABLE",
                "gold_verified_with_other_verified", "questions_with_2plus_verified"]


def audit(runs, vers, n_boot=1000, seed=0) -> dict:
    S, Y, X, cases = build_arrays(runs, vers)
    res = stats(S, Y, X)
    uniq = np.unique(cases)
    by_case = {c: np.where(cases == c)[0] for c in uniq}
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in KEYS_WITH_CI}
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by_case[c] for c in pick])
        b = stats(S[idx], Y[idx], X[idx])
        for k in KEYS_WITH_CI:
            boots[k].append(b[k])
    res["ci95"] = {}
    for k, v in boots.items():
        v = np.array(v, dtype=float)
        if np.isnan(v).all():
            res["ci95"][k] = None
        else:
            lo, hi = np.nanpercentile(v, [2.5, 97.5])
            res["ci95"][k] = [float(lo), float(hi)]
            res.setdefault("n_boot_valid", {})[k] = int((~np.isnan(v)).sum())
    res["n_cases"] = int(len(uniq))
    g = np.where(Y, S, PAD).max(1)
    for c, name in NAMES.items():   # how many distinct cases sit behind each count (questions on one case share images)
        res[f"gold_{name}_cases"] = int(len(np.unique(cases[g == c])))
    res["n_boot"] = n_boot
    res["seed"] = seed
    return res


def _p(x):
    return "n/a" if x is None or x != x else f"{100 * x:.1f}%"


def _ci(r, k, pts=False):
    c = r["ci95"].get(k)
    if not c:
        return "n/a"
    return f"{100 * c[0]:+.1f} to {100 * c[1]:+.1f}" if pts else f"{100 * c[0]:.1f} to {100 * c[1]:.1f}"


def to_markdown(r: dict) -> str:
    base = r["base_rate"]
    rows = ["| Verdict on an option | Options | Correct | P(correct) (95% CI) |", "|---|---|---|---|"]
    for name in ["VERIFIED", "UNCERTAIN", "CONFLICT", "UNVERIFIABLE"]:
        n = r[f"n_{name}"]
        k = round(r[f"p_correct_{name}"] * n) if n else 0
        rows.append(f"| {name.lower()} | {n} | {k} | {_p(r[f'p_correct_{name}'])} ({_ci(r, f'p_correct_{name}')}) |")
    au = r["ci95"].get("auroc")
    txt = "\n".join(rows)
    txt += (f"\n\nBase rate (one correct option in six): {_p(base)}. {r['n_questions']} questions, {r['n_cases']} cases, "
            f"{r['n_options']} options.\n\n"
            f"- Verified minus conflict, in points: {100 * r['verified_minus_conflict']:+.1f} "
            f"({_ci(r, 'verified_minus_conflict', pts=True)}). An informative verifier gives a clearly positive number.\n"
            f"- AUROC of the support score for correct vs incorrect option: {r['auroc']:.3f}"
            f"{'' if not au else f' ({au[0]:.3f} to {au[1]:.3f})'} over {r['n_scored_options']} scored options; 0.5 is chance.\n"
            f"- The verifier's own pick (the only VERIFIED option) exists for {_p(r['pick_coverage'])} of questions "
            f"and is right {_p(r['pick_accuracy'])} of the time ({_ci(r, 'pick_accuracy')}); chance is about {_p(base)}.\n"
            f"- Of the gold options: {_p(r['gold_VERIFIED'])} verified, {_p(r['gold_UNCERTAIN'])} uncertain, "
            f"{_p(r['gold_CONFLICT'])} contradicted (in {r['gold_CONFLICT_cases']} cases), {_p(r['gold_UNVERIFIABLE'])} unverifiable. "
            f"{_p(r['questions_with_2plus_verified'])} of questions have two or more VERIFIED options.")
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="A_test.jsonl (gold answers and case ids)")
    ap.add_argument("--ver", required=True, help="verification file with every option A-F (V_<ensemble>_A_test.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    r = audit(read_jsonl(a.run), read_jsonl(a.ver), a.boot, a.seed)
    json.dump(r, open(a.out, "w"), indent=1)
    print(to_markdown(r))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
