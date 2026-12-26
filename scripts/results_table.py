"""Write the benchmark table into README.md from a results.json, so the README never holds a
number that is not in a results file.

  python scripts/results_table.py results/smoke/results.json --stage smoke
  python scripts/results_table.py results/full/results.json  --stage full

It replaces the text between `<!-- RESULTS:<stage> -->` and `<!-- /RESULTS:<stage> -->` in README.md.
With `--option-audit results/<stage>/option_audit_independent.json` it fills `<!-- OPTIONS:<stage> -->` the same way.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def f(x, pct=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{100 * x:.1f}%" if pct else f"{x:.3f}"


def ci(v):
    return "n/a" if not v else f"{100 * v[0]:.1f} to {100 * v[1]:.1f}"


def table(r: dict) -> str:
    rows = ["| Setup | Accuracy | Coverage | Accuracy when answering (95% CI) | Change vs A, accuracy when answering (95% CI, points) |",
            "|---|---|---|---|---|"]
    for name, s in r["setups"].items():
        c = s.get("ci95", {}).get("selective_accuracy")
        d = s.get("delta_selective_vs_A_ci95")
        rows.append(f"| {name} | {f(s['accuracy'])} | {f(s['coverage'])} | {f(s['selective_accuracy'])} ({ci(c)}) | "
                    f"{'-' if name.startswith('A:') else ('n/a' if not d else f'{100 * d[0]:+.1f} to {100 * d[1]:+.1f}')} |")
    vc = r.get("verifier_coverage", {}).get("independent") or {}
    cov = ("Verifier verdicts on the answered options (independent ensemble): "
           + ", ".join(f"{k.lower()} {100 * v:.0f}%" for k, v in vc.items()) + ".") if vc else ""
    rc = r.get("risk_coverage", {}).get("independent")
    aurc = (f" AURC (lower is better): verifier support score {rc['aurc']:.3f}, random ordering {rc['aurc_random']:.3f}."
            if rc and rc.get("aurc") == rc.get("aurc") else "")
    return "\n".join(rows) + f"\n\n{r['n_questions']} test questions from {r['n_cases']} cases. {cov}{aurc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--stage", required=True, choices=["smoke", "full"])
    ap.add_argument("--option-audit", help="option_audit_<ensemble>.json; fills the OPTIONS block of the stage")
    ap.add_argument("--readme", default=os.path.join(os.path.dirname(__file__), "..", "README.md"))
    a = ap.parse_args()
    r = json.load(open(a.results))
    pat = re.compile(rf"(<!-- RESULTS:{a.stage} -->)(.*?)(<!-- /RESULTS:{a.stage} -->)", re.S)
    text = open(a.readme, encoding="utf-8").read()
    if not pat.search(text):
        raise SystemExit(f"markers for stage '{a.stage}' not found in {a.readme}")
    new = pat.sub(lambda m: f"{m.group(1)}\n{table(r)}\n{m.group(3)}", text)
    if a.option_audit:
        from mverify.bench.option_audit import to_markdown
        pat2 = re.compile(rf"(<!-- OPTIONS:{a.stage} -->)(.*?)(<!-- /OPTIONS:{a.stage} -->)", re.S)
        if not pat2.search(new):
            raise SystemExit(f"OPTIONS markers for stage '{a.stage}' not found in {a.readme}")
        new = pat2.sub(lambda m: f"{m.group(1)}\n{to_markdown(json.load(open(a.option_audit)))}\n{m.group(3)}", new)
    open(a.readme, "w", encoding="utf-8").write(new)
    print(f"README results table updated for stage '{a.stage}' ({r['n_questions']} questions)"
          + (" and option audit" if a.option_audit else ""))


if __name__ == "__main__":
    main()
