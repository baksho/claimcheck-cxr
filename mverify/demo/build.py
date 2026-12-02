"""Build the standalone demo page (one HTML file, no server, no network).

  python -m mverify.demo.build --demo results/demo_data.json --results results/results.json \
      --out demo/index.html [--results-note "..."]

--results is optional; without it the Benchmark view says how to produce the numbers.
"""
from __future__ import annotations

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _clean(o):
    """JSON has no NaN/Infinity; the browser's JSON.parse rejects them."""
    if isinstance(o, float):
        return None if o != o or o in (float("inf"), float("-inf")) else o
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def build(demo: dict, results: dict | None, note: str | None, policy: dict | None) -> str:
    payload = json.dumps(_clean({"demo": demo, "results": results, "note": note, "policy": policy}), allow_nan=False)
    payload = payload.replace("</", "<\\/")
    tpl = open(os.path.join(HERE, "template.html"), encoding="utf-8").read()
    return tpl.replace("/*__DATA__*/null", payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--results")
    ap.add_argument("--policy", help="policy.json from tune (shown in Method)")
    ap.add_argument("--results-note", help="banner over the benchmark numbers, e.g. for test runs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    demo = json.load(open(a.demo))
    res = json.load(open(a.results)) if a.results and os.path.exists(a.results) else None
    pol = json.load(open(a.policy)) if a.policy and os.path.exists(a.policy) else None
    html = build(demo, res, a.results_note, pol)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {a.out} ({len(html) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
