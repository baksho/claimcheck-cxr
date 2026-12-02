"""Setup C: run the specialist verifier over the answers in a run file (A or B).

For every question, every option A-F is verified once (images are analysed once and cached),
so the analysis can use the verdict for whichever letter the agent picked, and also study
the verifier on its own. Two ensemble variants:

  full         4 TorchXRayVision DenseNets (one is the same model as MedRAX's classifier tool)
  independent  the 3 DenseNets the agent never sees (drops densenet121-res224-all)

  python -m mverify.bench.verify_runs --data-dir DATA --run runs/A_test.jsonl \
      --ensemble independent --out runs/V_indep_test.jsonl
"""
from __future__ import annotations

import argparse
import json
import time

from .common import load_metadata, qid, read_jsonl, append_jsonl, LETTERS


def verify_row(row: dict, images: list[str], P=None) -> dict:
    from ..mc import verify_option, parse_question
    _, opts = parse_question(row["question"])
    out = {}
    for L in LETTERS:
        if L not in opts:
            continue
        v = verify_option(images, row["question"], L, P)
        out[L] = {"status": v.status, "score": v.score, "reason": v.reason, "how": v.how,
                  "claims": [{k: c.get(k) for k in ("finding", "present", "laterality", "status")}
                             for c in v.claims],
                  "evidence": [{"finding": c["finding"], "per_image": c.get("per_image", [])}
                               for c in v.claims if c.get("per_image")]}
    guard = {}
    if images:
        from ..guard import check
        guard = {p: check(p).to_dict() for p in images}
    return {"options": out, "guard": guard}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--run", required=True, help="run JSONL from mverify.bench.run (gives question ids + images)")
    ap.add_argument("--ensemble", choices=["full", "independent"], default="full")
    ap.add_argument("--policy", help="policy.json from mverify.bench.tune (default: Policy())")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from ..specialists import set_ensemble
    from ..verify import Policy
    set_ensemble(independent=a.ensemble == "independent")
    P = Policy(**json.load(open(a.policy))["policy"]) if a.policy else Policy()
    rows = {qid(r): r for r in load_metadata(a.data_dir)}
    runs = {r["question_id"]: r for r in read_jsonl(a.run)}
    done = {r["question_id"] for r in read_jsonl(a.out)}
    todo = [q for q in runs if q not in done]
    # group by image set so the per-image cache is reused across a case's questions
    todo.sort(key=lambda q: (runs[q]["case_id"], q))
    print(f"{len(runs)} answered questions, {len(todo)} to verify ({a.ensemble} ensemble)")
    from ..specialists import DEVICE
    print(f"specialists on {DEVICE}")
    t0, n_err = time.time(), 0
    for i, q in enumerate(todo, 1):
        rec = {"question_id": q, "ensemble": a.ensemble}
        try:
            rec.update(verify_row(rows[q], runs[q]["images"], P))
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            n_err += 1
            if n_err <= 3:
                print("verify error on", q, "->", rec["error"], flush=True)
            if i == n_err and i >= 5:   # every question so far failed: a code/setup fault, not data
                raise SystemExit(f"the first {i} questions all failed to verify; stopping (output so far kept)")
        append_jsonl(a.out, rec)
        if i % 25 == 0 or i == len(todo):
            print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.1f}s/q  errors {n_err}", flush=True)
    if todo and n_err / len(todo) > 0.05:
        raise SystemExit(f"{n_err}/{len(todo)} questions failed to verify (>5%); see the errors above. "
                         f"Delete {a.out} after fixing the cause and rerun.")


if __name__ == "__main__":
    main()
