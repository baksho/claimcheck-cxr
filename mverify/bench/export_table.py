"""One compact record per benchmark question, for the results page and for later analysis.

Combines the agent runs (A, B), the verifier output over A's answers (per option, per
ensemble) and the answer-or-abstain decision of every policy into `questions.json`. When the
ChestAgentBench folder is given, the question text and the six options are added; without it the
table still works (the page then shows what the verifier read from each option instead of the text).

  python -m mverify.bench.export_table --run-a runs/A_test.jsonl --run-b runs/B_test.jsonl \
      --ver-full runs/V_full_A_test.jsonl --ver-indep runs/V_independent_A_test.jsonl \
      [--data-dir /content/chestagentbench] --out results/smoke/questions.json

Only numpy-free standard library, so it runs anywhere.
"""
from __future__ import annotations

import argparse
import json
import os

from .common import LETTERS, read_jsonl
from .decide import POLICIES, decide, decide_a, decide_b

SCHEMA = 1


def _latest(path):
    return {r["question_id"]: r for r in read_jsonl(path)} if path else {}


def _option(o: dict) -> dict:
    """The part of a verifier verdict the page needs: status, score, why, and the claims it read."""
    claims = [[c.get("finding"), c.get("present"), c.get("status")] for c in (o.get("claims") or [])]
    score = o.get("score")
    return {"s": o.get("status", "UNVERIFIABLE"), "x": None if score is None else round(float(score), 3),
            "why": (o.get("reason") or "")[:140], "claims": claims}


def build(run_a: dict, run_b: dict, vers: dict, meta: dict | None = None, text: dict | None = None) -> dict:
    """run_a, run_b: {question_id: row}; vers: {ensemble: {question_id: verifier row}};
    text: {question_id: (stem, {letter: option text})} (optional)."""
    questions = []
    for q in sorted(run_a):
        a = run_a[q]
        rec = {"id": q, "case": a.get("case_id"), "cats": a.get("categories") or [], "gold": a.get("answer"),
               "a": {"letter": a.get("pred_forced") or "", "correct": decide_a(a)["correct"],
                     "tools": list(a.get("tools_used") or [])}}
        if q in run_b:
            d = decide_b(run_b[q])
            rec["b"] = {"letter": d["letter"], "abstained": bool(run_b[q].get("abstained")), "correct": d["correct"]}
        rec["v"] = {}
        rec["c"] = {}
        for ens, V in vers.items():
            row = V.get(q)
            if row and row.get("options"):
                rec["v"][ens] = {L: _option(o) for L, o in row["options"].items()}
            rec["c"][ens] = {p: decide(a, row, p)["answered"] for p in POLICIES}
        if text and q in text:
            rec["stem"], rec["options"] = text[q]
        questions.append(rec)
    return {"schema": SCHEMA, "meta": meta or {}, "n": len(questions), "questions": questions}


def load_text(data_dir: str) -> dict:
    from ..mc import parse_question
    from .common import load_metadata, qid
    return {qid(r): parse_question(r["question"]) for r in load_metadata(data_dir)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-a", required=True)
    ap.add_argument("--run-b")
    ap.add_argument("--ver-full")
    ap.add_argument("--ver-indep")
    ap.add_argument("--data-dir", help="ChestAgentBench folder: adds question text and options")
    ap.add_argument("--stage", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run_a = _latest(a.run_a)
    vers = {k: _latest(p) for k, p in (("full", a.ver_full), ("independent", a.ver_indep)) if p}
    model = next((r.get("model") for r in run_a.values() if r.get("model")), None)
    text = load_text(a.data_dir) if a.data_dir and os.path.exists(os.path.join(a.data_dir, "metadata.jsonl")) else None
    out = build(run_a, _latest(a.run_b), vers, {"model": model, "stage": a.stage, "letters": LETTERS}, text)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {a.out}: {out['n']} questions, text {'included' if text else 'not included'}")


if __name__ == "__main__":
    main()
