import itertools

import numpy as np

from mverify.bench.option_audit import audit, auroc, build_arrays, stats, to_markdown, CODES

L = "ABCDEF"


def make(n_q, informative, seed=0):
    rng = np.random.default_rng(seed)
    runs, vers = [], []
    for q in range(n_q):
        gold = L[rng.integers(6)]
        runs.append({"question_id": f"q{q}", "case_id": f"c{q // 2}", "answer": gold})
        opts = {}
        for x in L:
            if informative:
                st, sc = ("VERIFIED", 0.4) if x == gold else ("CONFLICT", -0.4)
            else:
                st = rng.choice(["VERIFIED", "CONFLICT", "UNCERTAIN"])
                sc = float(rng.normal())
            opts[x] = {"status": st, "score": sc}
        vers.append({"question_id": f"q{q}", "options": opts})
    return runs, vers


def test_auroc_matches_bruteforce_with_ties():
    rng = np.random.default_rng(1)
    s = rng.integers(0, 5, 60).astype(float)           # many ties
    y = rng.random(60) < 0.3
    pos, neg = s[y], s[~y]
    brute = np.mean([(p > n) + 0.5 * (p == n) for p, n in itertools.product(pos, neg)])
    assert abs(auroc(s, y) - brute) < 1e-12


def test_constant_scores_give_chance():
    assert auroc(np.ones(10), np.array([1, 0] * 5)) == 0.5


def test_informative_verifier():
    runs, vers = make(60, True)
    r = audit(runs, vers, n_boot=50)
    assert r["auroc"] == 1.0
    assert r["p_correct_VERIFIED"] == 1.0 and r["p_correct_CONFLICT"] == 0.0
    assert r["pick_coverage"] == 1.0 and r["pick_accuracy"] == 1.0
    assert r["gold_VERIFIED"] == 1.0 and r["questions_with_2plus_verified"] == 0.0
    assert r["ci95"]["auroc"] == [1.0, 1.0]
    assert r["gold_VERIFIED_cases"] == 30 and r["gold_CONFLICT_cases"] == 0


def test_uninformative_verifier_is_near_chance():
    runs, vers = make(1500, False, seed=3)
    r = audit(runs, vers, n_boot=30)
    assert abs(r["auroc"] - 0.5) < 0.05
    assert abs(r["base_rate"] - 1 / 6) < 1e-9
    assert abs(r["p_correct_VERIFIED"] - 1 / 6) < 0.03
    lo, hi = r["ci95"]["auroc"]
    assert lo < 0.5 < hi


def test_unverifiable_and_missing_scores():
    runs = [{"question_id": "q", "case_id": "c", "answer": "A"}]
    vers = [{"question_id": "q", "options": {x: {"status": "UNVERIFIABLE", "score": None} for x in L}}]
    S, Y, X, _ = build_arrays(runs, vers)
    s = stats(S, Y, X)
    assert s["n_UNVERIFIABLE"] == 6 and s["n_VERIFIED"] == 0
    assert np.isnan(s["auroc"]) and np.isnan(s["pick_accuracy"]) and s["pick_coverage"] == 0.0
    assert s["gold_UNVERIFIABLE"] == 1.0


def test_fewer_than_six_options_and_markdown():
    runs, vers = make(20, True)
    for v in vers:
        v["options"].pop("F")
    runs = [{**r, "answer": r["answer"] if r["answer"] != "F" else "A"} for r in runs]
    r = audit(runs, vers, n_boot=10)
    assert r["n_options"] == 20 * 5
    assert "P(correct)" in to_markdown(r)


def test_only_questions_in_both_files_are_used():
    runs, vers = make(10, True)
    assert audit(runs[:4], vers, n_boot=5)["n_questions"] == 4
