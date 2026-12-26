"""The results page: per-question table, insights, and the built page. numpy and pytest only."""
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
SMOKE = os.path.join(ROOT, "results", "smoke")

from mverify.bench import insights as ins  # noqa: E402
from mverify.demo import build as pagebuild  # noqa: E402

have = pytest.mark.skipif(not os.path.exists(os.path.join(SMOKE, "questions.json")), reason="no committed stage")


def _q(case, gold, a, ok_a, b_abst=False, ok_b=False):
    return {"id": f"{case}-{gold}", "case": case, "cats": ["x"], "gold": gold,
            "a": {"letter": a, "correct": ok_a, "tools": ["t"]},
            "b": {"letter": "" if b_abst else a, "abstained": b_abst, "correct": ok_b},
            "v": {"independent": {a: {"s": "VERIFIED", "x": 1, "why": "", "claims": []}}},
            "c": {"independent": {"mid": True}}}


def test_boot_ci_deterministic_and_whole_cases():
    qs = [_q(i // 3, "A", "A", i % 2 == 0) for i in range(30)]
    stat = lambda s: sum(q["a"]["correct"] for q in s) / len(s)
    one, two = ins.boot_ci(qs, stat, reps=200), ins.boot_ci(qs, stat, reps=200)
    assert one == two and one[0] <= 0.5 <= one[1]
    assert ins.boot_ci([], stat) is None


def test_boot_ci_none_when_stat_undefined():
    qs = [_q(0, "A", "A", True)]
    assert ins.boot_ci(qs, lambda s: None, reps=20) is None


def test_headline_rules():
    row = lambda i, t: {"id": i, "tone": t}
    assert ins.headline([row("Q1", "good"), row("Q3", "muted"), row("Q7", "muted")])["tone"] == "good"
    assert ins.headline([row("Q1", "crit"), row("Q3", "good")])["tone"] == "crit"
    assert ins.headline([row("Q1", "muted"), row("Q3", "muted")])["tone"] == "warn"
    assert ins.headline([])["tone"] == "muted"


@have
def test_table_reproduces_results_json():
    t = json.load(open(os.path.join(SMOKE, "questions.json")))
    r = json.load(open(os.path.join(SMOKE, "results.json")))
    Q = t["questions"]
    assert len(Q) == r["n_questions"]
    assert abs(sum(q["a"]["correct"] for q in Q) / len(Q) - r["setups"]["A: MedRAX"]["accuracy"]) < 1e-9
    ans = [q for q in Q if q["c"]["independent"]["mid"]]
    s = r["setups"]["C[independent/mid]: MedRAX + verifier"]
    assert abs(len(ans) / len(Q) - s["coverage"]) < 1e-9
    assert abs(sum(q["a"]["correct"] for q in ans) / len(ans) - s["selective_accuracy"]) < 1e-9


@have
def test_insights_on_smoke_are_consistent():
    p = pagebuild.load_stage(SMOKE)
    i = p["insights"]
    assert [r["id"] for r in i["scorecard"]] == [f"Q{k}" for k in range(1, 8)]
    assert i["headline"]["tone"] in {"good", "warn", "crit", "muted"}
    for r in i["scorecard"]:
        assert r["label"] and r["headline"]


@have
def test_built_page_is_data_driven_and_valid(tmp_path):
    p = pagebuild.load_stage(SMOKE)
    html = pagebuild.render(p)
    assert p["demo"]["meta"]["vlm_is_real"] is True       # the chip is driven by this flag
    assert ("/*__DATA__*/null" in html) is False            # placeholder was replaced (bool: keeps failures fast)
    json.dumps(pagebuild._clean(p), allow_nan=False)        # raises on NaN / Infinity
    if shutil.which("node"):
        js = re.findall(r"<script>(.*?)</script>", html, re.S)[-1]
        f = tmp_path / "page.js"
        f.write_text(js)
        r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[:500]


def test_auto_falls_back_to_offline_sample(tmp_path):
    (tmp_path / "demo_data.json").write_text(json.dumps({"cases": [], "vlm_is_real": False}))
    assert pagebuild.pick_stage(str(tmp_path)) is None
