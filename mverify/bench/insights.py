"""Derived analyses for the results page, computed from the per-question table and the result files.

Everything here is a fixed rule applied to numbers that are already on disk, so a page rebuilt after
a new run (Stage 2, another backbone) states what that run shows, not what the smoke run showed.
Intervals are 95% percentile bootstraps over whole cases (questions on one case share images).

  insights(table, results, audit, data_audit, policy) -> dict   # JSON-serialisable
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict

import numpy as np

STATUSES = ("VERIFIED", "UNCERTAIN", "CONFLICT", "UNVERIFIABLE")
REPS = 1000


def _pct(v, q):
    return float(np.percentile(v, q))


def boot_ci(questions: list[dict], stat, reps: int = REPS, seed: int = 0):
    """95% interval of stat(list_of_questions) when whole cases are resampled; None if stat is never defined.
    Returns [lo, hi, n_valid_resamples]."""
    by = defaultdict(list)
    for q in questions:
        by[q["case"]].append(q)
    ids = sorted(by)
    if not ids:
        return None
    rng, vals = random.Random(seed), []
    for _ in range(reps):
        sample = [q for c in (rng.choice(ids) for _ in ids) for q in by[c]]
        v = stat(sample)
        if v is not None and v == v:
            vals.append(v)
    if not vals:
        return None
    return [_pct(vals, 2.5), _pct(vals, 97.5), len(vals)]


def _chosen_status(q: dict, ens: str) -> str:
    letter = q["a"]["letter"]
    return ((q.get("v", {}).get(ens) or {}).get(letter) or {}).get("s", "UNVERIFIABLE")


def accuracy_by_verdict(Q: list[dict], ens: str) -> dict:
    """How often A was right, split by the verdict on the option A chose. If the verdict carries
    information about A's errors, VERIFIED should sit above and CONFLICT below A's overall accuracy."""
    def acc(sample, st=None):
        s = [x for x in sample if st is None or _chosen_status(x, ens) == st]
        return sum(x["a"]["correct"] for x in s) / len(s) if s else None
    out = {"overall": {"n": len(Q), "accuracy": acc(Q), "ci95": boot_ci(Q, acc)}}
    for st in STATUSES:
        sub = [x for x in Q if _chosen_status(x, ens) == st]
        out[st] = {"n": len(sub), "accuracy": acc(Q, st),
                   "ci95": boot_ci(Q, lambda s, st=st: acc(s, st)) if sub else None}
    return out


def letter_distribution(Q: list[dict]) -> dict:
    """Gold answers against what A and B chose: the benchmark's letter prior and the backbone's bias."""
    letters = sorted({x for q in Q for x in (q["gold"], q["a"]["letter"]) if x})
    n = len(Q) or 1
    gold, a = Counter(q["gold"] for q in Q), Counter(q["a"]["letter"] for q in Q)
    b = Counter(q["b"]["letter"] for q in Q if "b" in q and not q["b"]["abstained"])
    nb = sum(b.values()) or 1
    top = max(gold.values(), default=0)
    return {"letters": letters, "gold": {L: gold[L] / n for L in letters}, "a": {L: a[L] / n for L in letters},
            "b": {L: b[L] / nb for L in letters}, "prior_letter": max(gold, key=gold.get) if gold else None,
            "prior_accuracy": top / n}


def overlap(Q: list[dict], ens: str, pol: str) -> dict:
    """Do B's self-abstentions and C's withholdings catch the same questions? Cells give n and A's accuracy."""
    cells = {}
    for b_abst in (True, False):
        for c_with in (True, False):
            sub = [q for q in Q if "b" in q and q["b"]["abstained"] == b_abst and (not q["c"][ens][pol]) == c_with]
            cells[f"b{int(b_abst)}c{int(c_with)}"] = {
                "n": len(sub), "a_accuracy": (sum(q["a"]["correct"] for q in sub) / len(sub)) if sub else None}
    return {"ens": ens, "policy": pol, "cells": cells}


def abstention_gain(Q: list[dict], withheld) -> dict:
    """Share of withheld questions whose forced answer was wrong, minus the overall error rate (which is what
    withholding at random would give). `withheld(q)` -> (is_withheld, forced_answer_correct)."""
    def gain(sample):
        w = [withheld(q) for q in sample]
        wr = [c for h, c in w if h]
        if not wr:
            return None
        err = 1 - sum(c for _, c in w) / len(w)
        return (1 - sum(wr) / len(wr)) - err
    w = [withheld(q) for q in Q]
    wr = [c for h, c in w if h]
    err = 1 - sum(c for _, c in w) / len(w) if w else float("nan")
    return {"n_withheld": len(wr), "precision": (1 - sum(wr) / len(wr)) if wr else None, "random": err,
            "gain": gain(Q), "ci95": boot_ci(Q, gain)}


def tool_use(Q: list[dict]) -> list[dict]:
    """A's accuracy by which tools it called (descriptive; the agent chooses its tools per question)."""
    groups = {"called the classifier": lambda q: "chest_xray_classifier" in q["a"]["tools"],
              "report generator only": lambda q: q["a"]["tools"] and "chest_xray_classifier" not in q["a"]["tools"],
              "called no tool": lambda q: not q["a"]["tools"]}
    rows = []
    for name, f in groups.items():
        sub = [q for q in Q if f(q)]
        if not sub:
            continue
        acc = lambda s, f=f: (sum(x["a"]["correct"] for x in s if f(x)) / sum(1 for x in s if f(x))) if any(f(x) for x in s) else None
        rows.append({"group": name, "n": len(sub), "accuracy": sum(q["a"]["correct"] for q in sub) / len(sub),
                     "ci95": boot_ci(Q, acc)})
    return rows


def _setup(results: dict, prefix: str):
    for k, v in results["setups"].items():
        if k.startswith(prefix):
            return k, v
    return None, None


def _rel(lo, hi, pos, neg, none):
    if lo is None or hi is None:
        return none
    return pos if lo > 0 else neg if hi < 0 else none


def _b_abstention(ins: dict) -> str:
    g = (ins.get("abstention") or {}).get("B")
    if not g or not g.get("ci95") or g.get("precision") is None:
        return ""
    lo, hi = g["ci95"][0], g["ci95"][1]
    return (f" B's own abstentions: {100 * g['precision']:.1f}% of {g['n_withheld']} withheld answers were wrong "
            f"against {100 * g['random']:.1f}% at random (difference {100 * g['gain']:+.1f} points, interval "
            f"{100 * lo:+.1f} to {100 * hi:+.1f}).")


def scorecard(results: dict, audits: dict, ins: dict, data_audit: dict | None) -> list[dict]:
    """One row per research question (docs/EXPERIMENTS.md), with a verdict from a fixed rule:
    an interval that excludes the no-effect value is a finding; one that contains it is 'not shown'."""
    f1 = lambda x: "–" if x is None else f"{100 * x:.1f}%"
    pts = lambda x: f"{100 * x:+.1f}"
    rows = []
    _, A = _setup(results, "A:")
    kc, C = _setup(results, "C[independent/mid]")
    if C is None:
        kc, C = _setup(results, "C[")
    _, B = _setup(results, "B:")
    d = C.get("delta_selective_vs_A_ci95") if C else None
    if C and d:
        label = _rel(d[0], d[1], "Helps", "Hurts", "Not shown")
        rows.append({"id": "Q1", "q": "Does the mandatory verifier raise accuracy when answering?", "label": label,
                     "tone": {"Helps": "good", "Hurts": "crit"}.get(label, "warn"),
                     "headline": f"{f1(C['selective_accuracy'])} vs {f1(A['accuracy'])} for A",
                     "detail": f"C answers {f1(C['coverage'])} of questions. Change in accuracy when answering: "
                               f"{pts(d[0])} to {pts(d[1])} points (95% interval)"
                               + (", which includes zero." if label == "Not shown" else ".")})
    bd = B.get("delta_selective_vs_A_ci95") if B else None
    if C and d and B and bd:
        label = "C better" if d[0] > bd[1] else "B better" if bd[0] > d[1] else "Not separable"
        rows.append({"id": "Q2", "q": "Is mandatory checking better than asking the agent to check itself (B)?",
                     "label": label, "tone": "good" if label != "Not separable" else "warn",
                     "headline": f"B {f1(B['selective_accuracy'])} at {f1(B['coverage'])} answered; "
                                 f"C {f1(C['selective_accuracy'])} at {f1(C['coverage'])}",
                     "detail": f"Change vs A, B: {pts(bd[0])} to {pts(bd[1])}; C: {pts(d[0])} to {pts(d[1])} points. "
                               + ("The intervals overlap." if label == "Not separable" else "The intervals do not overlap.")
                               + _b_abstention(ins)})
    g = ins.get("abstention", {}).get("C")
    if g and g.get("ci95"):
        lo, hi = g["ci95"][0], g["ci95"][1]
        label = _rel(lo, hi, "Informative", "Worse than chance", "Not shown")
        rows.append({"id": "Q3", "q": "Are the withheld answers wrong more often than random withholding would give?",
                     "label": label, "tone": {"Informative": "good", "Worse than chance": "crit"}.get(label, "warn"),
                     "headline": f"{f1(g['precision'])} of {g['n_withheld']} withheld answers were wrong; random gives {f1(g['random'])}",
                     "detail": f"Difference {pts(g['gain'])} points (95% interval {pts(lo)} to {pts(hi)})."})
    _, F = _setup(results, "C[full/mid]")
    if C and F:
        rows.append({"id": "Q4", "q": "Does sharing a classifier with the agent's own tool matter (full vs independent ensemble)?",
                     "label": "Descriptive", "tone": "muted",
                     "headline": f"independent {f1(C['selective_accuracy'])}, full {f1(F['selective_accuracy'])} when answering",
                     "detail": f"Coverage {f1(C['coverage'])} and {f1(F['coverage'])}. No interval for the difference between the two."})
    vc = (results.get("verifier_coverage") or {}).get("independent") or next(iter((results.get("verifier_coverage") or {}).values()), {})
    if vc:
        unv = vc.get("UNVERIFIABLE", 0)
        det = f"{f1(1 - unv)} of A's chosen answers could be checked."
        if data_audit:
            det += (f" On the full test split, {f1(data_audit.get('questions_with_frontal_image'))} of questions have a frontal image "
                    f"and the correct option is checkable for {f1(data_audit.get('correct_option_checkable'))}.")
        rows.append({"id": "Q5", "q": "How much of the benchmark can the verifier touch at all?", "label": "Descriptive",
                     "tone": "muted", "headline": f"{f1(unv)} of chosen answers had nothing to check", "detail": det})
    pc = results.get("per_category") or {}
    if pc and kc:
        diffs = [(c, v[kc]["selective_accuracy"] - v["A: MedRAX"]["accuracy"], v["A: MedRAX"]["n"]) for c, v in pc.items()
                 if v[kc].get("selective_accuracy") == v[kc].get("selective_accuracy") and v[kc].get("selective_accuracy") is not None]
        if diffs:
            lo, hi = min(diffs, key=lambda t: t[1]), max(diffs, key=lambda t: t[1])
            rows.append({"id": "Q6", "q": "Which question categories benefit?", "label": "Descriptive", "tone": "muted",
                         "headline": f"change from A ranges {pts(lo[1])} ({lo[0]}) to {pts(hi[1])} ({hi[0]}) points",
                         "detail": f"Categories hold {min(d[2] for d in diffs)} to {max(d[2] for d in diffs)} questions and overlap, "
                                   "so no category-level claim is made."})
    ai = audits.get("independent") or next(iter(audits.values()), None)
    if ai and ai.get("ci95", {}).get("auroc"):
        lo, hi = ai["ci95"]["auroc"]
        label = "Informative" if lo > .5 else "Inverted" if hi < .5 else "No separation detected"
        pv = ai["p_correct_VERIFIED"]
        rows.append({"id": "Q7", "q": "Do the verdicts on the six options separate the correct option from the wrong ones? (backbone-independent)",
                     "label": label, "tone": {"Informative": "good", "Inverted": "crit"}.get(label, "warn"),
                     "headline": f"AUROC {ai['auroc']:.2f} ({lo:.2f} to {hi:.2f}); verified options correct {f1(pv)} (chance {f1(ai['base_rate'])})",
                     "detail": f"{ai['n_options']} options from {ai['n_questions']} questions and {ai['n_cases']} cases."})
    return rows


def headline(rows: list[dict]) -> dict:
    """One sentence from the three decisive questions (Q1, Q3, Q7)."""
    key = [r for r in rows if r["id"] in ("Q1", "Q3", "Q7")]
    good = [r["id"] for r in key if r["tone"] == "good"]
    bad = [r["id"] for r in key if r["tone"] == "crit"]
    if not key:
        return {"tone": "muted", "text": "No verdicts to summarise."}
    if good and not bad:
        return {"tone": "good", "text": f"Of the {len(key)} decisive questions ({', '.join(r['id'] for r in key)}), "
                                        f"{len(good)} show a clear effect ({', '.join(good)})."}
    if bad:
        return {"tone": "crit", "text": f"The verifier does worse than no verifier on {', '.join(bad)}."}
    return {"tone": "warn", "text": f"None of the {len(key)} decisive questions ({', '.join(r['id'] for r in key)}) shows a clear "
                                     "effect on this sample: every interval includes the no-effect value."}


def insights(table: dict, results: dict, audits: dict | None = None, data_audit: dict | None = None) -> dict:
    Q = table["questions"]
    audits = audits or {}
    out = {"n_questions": len(Q), "n_cases": len({q["case"] for q in Q})}
    ens_list = sorted({e for q in Q for e in q.get("v", {})})
    out["a_by_verdict"] = {e: accuracy_by_verdict(Q, e) for e in ens_list}
    out["letters"] = letter_distribution(Q)
    out["tools"] = tool_use(Q)
    main = "independent" if "independent" in ens_list else (ens_list[0] if ens_list else None)
    if main:
        out["overlap"] = overlap([q for q in Q if "b" in q], main, "mid") if any("b" in q for q in Q) else None
        out["abstention"] = {"C": abstention_gain(Q, lambda q: (not q["c"][main]["mid"], q["a"]["correct"])),
                             "ensemble": main}
        if any("b" in q for q in Q):
            out["abstention"]["B"] = abstention_gain(
                [q for q in Q if "b" in q], lambda q: (q["b"]["abstained"], q["b"]["correct"]))
    rows = scorecard(results, audits, out, data_audit)
    out["scorecard"], out["headline"] = rows, headline(rows)
    caveats = [f"{out['n_questions']} questions from {out['n_cases']} cases; intervals resample whole cases."]
    _, A = _setup(results, "A:")
    _, P = _setup(results, "Always B")
    if A and P and A["accuracy"] < P["accuracy"]:
        caveats.append(f"The backbone ({table.get('meta', {}).get('model') or 'unknown'}) scores {100 * A['accuracy']:.1f}%, "
                       f"below the {100 * P['accuracy']:.1f}% of always answering the most common letter, so the "
                       "comparison of setups is weakly informative.")
    out["caveats"] = caveats
    return out
