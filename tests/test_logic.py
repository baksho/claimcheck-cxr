"""Fast tests: claim extraction and the abstention policy, with stubbed specialists (no models)."""
import numpy as np
import pytest

from mverify.claims import extract_claims, parse_json_claims, Claim
from mverify.specialists import FindingScore, ImageAnalysis, CLASSIFIER_WEIGHTS
from mverify.verify import Policy, verify_claim, decide, omission_sweep, specialist_change
from mverify.findings import VERIFIABLE


def C(text):
    return {(c.finding, c.present, c.laterality, c.change) for c in extract_claims(text)}


@pytest.mark.parametrize("text,expected", [
    ("Large right pleural effusion.", {("pleural effusion", True, "right", None)}),
    ("No pneumothorax.", {("pneumothorax", False, None, None)}),
    ("No pleural effusion or pneumothorax.", {("pleural effusion", False, None, None), ("pneumothorax", False, None, None)}),
    ("No effusion, but there is left lower lobe consolidation.",
     {("pleural effusion", False, None, None), ("consolidation", True, "left", None)}),
    ("Bilateral opacities, worse compared to prior.", {("lung opacity", True, "bilateral", "worse")}),
    ("The left pneumothorax has resolved.", {("pneumothorax", False, "left", "resolved")}),
    ("Heart size is normal.", {("cardiomegaly", False, None, None)}),
    ("ET tube in place.", {("support device", True, None, None)}),
])
def test_extract(text, expected):
    assert C(text) == expected


def test_json_parse_and_fallback():
    cl = parse_json_claims('{"findings":[{"finding":"Effusions","present":"yes","laterality":"Left"}]}')
    assert (cl[0].finding, cl[0].present, cl[0].laterality) == ("pleural effusion", True, "left")
    assert parse_json_claims("No pneumothorax.")[0].finding == "pneumothorax"


def fake(scores: dict, ctr=float("nan"), tta=0.01) -> ImageAnalysis:
    """scores: canonical finding -> list of 4 per-model scores."""
    out = {}
    for f, lab in VERIFIABLE.items():
        vals = scores.get(f, [0.2] * 4)
        out[lab] = FindingScore(lab, dict(zip(CLASSIFIER_WEIGHTS, vals)), tta)
    return ImageAnalysis("x", out, {}, ctr)


P = Policy()


def test_agree_verified():
    v = verify_claim(Claim("pleural effusion", True), fake({"pleural effusion": [.8, .8, .7, .9]}), None, P)
    assert v.status == "VERIFIED" and not v.conflict


def test_conflict_abstains_report():
    v = verify_claim(Claim("pleural effusion", True), fake({}), None, P)
    assert v.status == "ABSTAIN" and v.conflict
    assert decide([v])[0] == "ABSTAIN"


def test_specialists_split_abstains_without_conflict():
    v = verify_claim(Claim("edema", True), fake({"edema": [.9, .9, .2, .2]}), None, P)
    assert v.status == "ABSTAIN" and not v.conflict


def test_unstable_tta_abstains():
    v = verify_claim(Claim("edema", True), fake({"edema": [.9] * 4}, tta=0.2), None, P)
    assert v.status == "ABSTAIN"


def test_cardiomegaly_classifier_vs_segmenter():
    a = fake({"cardiomegaly": [.9] * 4}, ctr=0.40)          # classifier yes, CTR clearly normal
    v = verify_claim(Claim("cardiomegaly", True), a, None, P)
    assert v.status == "ABSTAIN" and "segmenter" in v.reason


def test_unverifiable_never_asserted():
    v = verify_claim(Claim("support device", True), fake({}), None, P)
    assert v.status == "UNVERIFIABLE" and v.safe_statement is None


def test_critical_omission_blocks_answer():
    a = fake({"pneumothorax": [.9] * 4})
    om = omission_sweep([Claim("pleural effusion", False)], a, P)
    assert any(o.claim["finding"] == "pneumothorax" for o in om)
    assert decide(om)[0] == "ABSTAIN"


def test_change_direction_and_noise():
    pri, cur = fake({"lung opacity": [.3] * 4}), fake({"lung opacity": [.8] * 4})
    assert specialist_change(pri, cur, "lung opacity", P)[0] == "worse"
    assert specialist_change(cur, pri, "lung opacity", P)[0] == "better"
    noisy = fake({"lung opacity": [.35] * 4}, tta=0.1)
    assert specialist_change(pri, noisy, "lung opacity", P)[0] != "worse"


def test_change_claim_conflict():
    pri, cur = fake({"lung opacity": [.3] * 4}), fake({"lung opacity": [.8] * 4})
    v = verify_claim(Claim("lung opacity", True, None, "better"), cur, pri, P)
    assert v.status == "ABSTAIN" and v.conflict


def test_view_change_blocks_cardiomegaly_comparison():
    pri, cur = fake({"cardiomegaly": [.2] * 4}), fake({"cardiomegaly": [.8] * 4})
    ch, ev = specialist_change(pri, cur, "cardiomegaly", P, ("PA", "AP Supine"))
    assert ch == "uncertain" and "projection" in ev["why"]
