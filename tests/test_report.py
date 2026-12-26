"""The report and README-table scripts must copy numbers from the committed results files, nothing else."""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMOKE = os.path.join(ROOT, "results", "smoke")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import pytest

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(SMOKE, "results.json")),
                                reason="no committed stage results")


def test_report_sections_and_numbers():
    from make_report import build
    r = json.load(open(os.path.join(SMOKE, "results.json")))
    text = build("smoke", SMOKE, None)
    for section in ["## Main results", "## Abstention", "## Per category", "## Option audit (independent ensemble)"]:
        assert section in text
    a = r["setups"]["A: MedRAX"]
    assert f"{100 * a['accuracy']:.1f}%" in text
    assert "nan" not in text.lower().replace("unverifiable", "")


def test_report_flags_flat_grid():
    from make_report import build
    pol = json.load(open(os.path.join(SMOKE, "policy.json")))
    flat = len({(g["coverage"], g["selective_accuracy"]) for g in pol["grid"]}) == 1
    assert ("tuning grid was flat" in build("smoke", SMOKE, None)) == flat


def test_results_table_fills_both_blocks(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("a\n<!-- RESULTS:smoke -->\nSENTINEL_STALE\n<!-- /RESULTS:smoke -->\nb\n<!-- OPTIONS:smoke -->\nSENTINEL_STALE\n<!-- /OPTIONS:smoke -->\nc\n")
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "results_table.py"), os.path.join(SMOKE, "results.json"),
                    "--stage", "smoke", "--readme", str(readme),
                    "--option-audit", os.path.join(SMOKE, "option_audit_independent.json")], check=True, cwd=ROOT)
    t = readme.read_text()
    assert "SENTINEL_STALE" not in t and "| A: MedRAX |" in t and "AUROC" in t and t.startswith("a\n") and t.rstrip().endswith("c")


def test_results_table_refuses_missing_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("no markers here\n")
    p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "results_table.py"), os.path.join(SMOKE, "results.json"),
                        "--stage", "smoke", "--readme", str(readme)], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode != 0 and readme.read_text() == "no markers here\n"
