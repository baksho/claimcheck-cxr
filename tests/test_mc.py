"""MC adapter parsing (fast, no models)."""
from mverify.mc import parse_question, option_claims, NEGATED_STEM

Q = """Which finding is present on the chest radiograph?
A) Right pleural effusion
B) Left pneumothorax
C) Normal study
D) Cardiomegaly with pulmonary edema
E) Cavitating lesion
F) Rib fracture"""


def test_parse():
    stem, o = parse_question(Q)
    assert stem.startswith("Which finding") and list(o) == list("ABCDEF")
    assert o["D"] == "Cardiomegaly with pulmonary edema"


def test_option_claims_direct():
    cl, how = option_claims("Which finding?", "Right pleural effusion")
    assert how == "option text" and (cl[0].finding, cl[0].present, cl[0].laterality) == ("pleural effusion", True, "right")


def test_option_claims_yes_no_and_side():
    cl, how = option_claims("Is there a pneumothorax?", "No")
    assert how == "yes/no on stem" and cl[0].finding == "pneumothorax" and cl[0].present is False
    cl, how = option_claims("On which side is the pleural effusion?", "Left")
    assert how == "side on stem" and cl[0].laterality == "left" and cl[0].present


def test_unverifiable_option():
    cl, how = option_claims("What is the most likely diagnosis?", "Sarcoidosis")
    assert how == "nothing checkable"


def test_negated_stem():
    assert NEGATED_STEM.search("Which of the following is NOT seen?")
    assert not NEGATED_STEM.search("Which finding is present?")


def test_global_normal():
    for t in ["No acute abnormality", "Normal chest radiograph", "No acute cardiopulmonary process."]:
        cl, how = option_claims("Which finding is present?", t)
        assert how == "normal study" and cl and all(not c.present for c in cl), t
    cl, how = option_claims("Which finding?", "Normal heart size")   # specific, not global
    assert how != "normal study"


def test_enlarged_heart_is_a_finding_not_a_change():
    from mverify.claims import extract_claims
    for t in ["Enlarged cardiac silhouette.", "The heart is enlarged.", "Cardiac enlargement."]:
        c = extract_claims(t)
        assert [(x.finding, x.present, x.change) for x in c] == [("cardiomegaly", True, None)], (t, c)
    c = extract_claims("Cardiomegaly has worsened.")
    assert c[0].change == "worse"
