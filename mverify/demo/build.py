"""Build the standalone results page (one HTML file, no server, no network).

From a stage folder written by the notebook (results/smoke, results/full): everything in it is picked up
by name, so the page always shows what the folder holds and nothing else:

  python -m mverify.demo.build --stage-dir results/smoke --out site/index.html
  python -m mverify.demo.build --auto results --out site/index.html     # results/full if present, else results/smoke

Files read from the stage folder (all optional except demo_data.json):
  demo_data.json  cases with the VLM's reads, worked benchmark questions   (mverify.demo.export)
  results.json    setups, intervals, risk-coverage, per category           (mverify.bench.analyze)
  policy.json     tuned thresholds and the tuning grid                     (mverify.bench.tune)
  questions.json  one record per question                                   (mverify.bench.export_table)
  option_audit_{independent,full}.json                                      (mverify.bench.option_audit)
  audit_test.json data audit of the whole test split                        (mverify.bench.audit_data)

Without a stage folder, `--demo results/demo_data.json` builds the offline sample page with scripted text
(labelled as such); the old flags `--demo --results --policy --results-note` still work.
"""
from __future__ import annotations

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
STAGE_LABELS = {"smoke": "Stage 1: smoke run", "full": "Stage 2: full subset"}
STAGE_NOTES = {"smoke": "Stage 1 smoke run: a small sample with wide intervals. It checks the pipeline; it is not the final benchmark."}


def _clean(o):
    """JSON has no NaN/Infinity; the browser's JSON.parse rejects them."""
    if isinstance(o, float):
        return None if o != o or o in (float("inf"), float("-inf")) else o
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def _load(path):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def pick_stage(root: str) -> str | None:
    """The newest stage that has numbers: full, then smoke."""
    for name in ("full", "smoke"):
        d = os.path.join(root, name)
        if os.path.exists(os.path.join(d, "results.json")) and os.path.exists(os.path.join(d, "demo_data.json")):
            return d
    return None


def load_stage(d: str) -> dict:
    """Everything the page can show for one stage folder."""
    name = os.path.basename(os.path.normpath(d))
    demo = _load(os.path.join(d, "demo_data.json"))
    if demo is None:
        raise FileNotFoundError(f"{d}/demo_data.json not found: run the notebook's page step first")
    results = _load(os.path.join(d, "results.json"))
    audits = {e: a for e in ("independent", "full") if (a := _load(os.path.join(d, f"option_audit_{e}.json")))}
    table = _load(os.path.join(d, "questions.json"))
    data_audit = _load(os.path.join(d, "audit_test.json"))
    ins = None
    if table and results:
        from ..bench.insights import insights
        ins = insights(table, results, audits, data_audit)
    return {"demo": demo, "results": results, "policy": _load(os.path.join(d, "policy.json")),
            "audits": audits, "data_audit": data_audit, "questions": table, "insights": ins,
            "stage": {"name": name, "label": STAGE_LABELS.get(name, name)},
            "note": STAGE_NOTES.get(name)}


def render(payload: dict) -> str:
    text = json.dumps(_clean(payload), allow_nan=False).replace("</", "<\\/")
    tpl = open(os.path.join(HERE, "template.html"), encoding="utf-8").read()
    return tpl.replace("/*__DATA__*/null", text)


def build(demo: dict, results: dict | None, note: str | None, policy: dict | None) -> str:
    """Kept for callers that pass the pieces directly."""
    return render({"demo": demo, "results": results, "note": note, "policy": policy})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-dir", help="results/smoke or results/full")
    ap.add_argument("--auto", metavar="RESULTS_DIR", help="use results/full if it has numbers, else results/smoke")
    ap.add_argument("--demo", help="demo_data.json (without a stage folder)")
    ap.add_argument("--results")
    ap.add_argument("--policy", help="policy.json from tune (shown in Method)")
    ap.add_argument("--results-note", help="banner over the benchmark numbers, e.g. for test runs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = a.stage_dir or (pick_stage(a.auto) if a.auto else None)
    if a.auto and not d:
        fallback = os.path.join(a.auto, "demo_data.json")
        if os.path.exists(fallback):
            print(f"no stage with numbers under {a.auto}; building the offline sample page ({fallback})")
            a.demo = fallback
    if d:
        payload = load_stage(d)
        if a.results_note:
            payload["note"] = a.results_note
        print(f"stage folder: {d}")
    elif a.demo:
        payload = {"demo": json.load(open(a.demo)), "results": _load(a.results), "policy": _load(a.policy),
                   "note": a.results_note}
    else:
        raise SystemExit("give --stage-dir, --auto, or --demo")
    html = render(payload)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {a.out} ({len(html) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
