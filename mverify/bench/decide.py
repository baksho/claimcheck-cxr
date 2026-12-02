"""Turn (agent answer, verifier verdicts) into answer-or-abstain decisions. Pure functions."""
from __future__ import annotations

POLICIES = {
    # abstain when the chosen option's verdict is in the set; UNVERIFIABLE passes through
    # except under 'strict' (answer only what the specialists confirmed)
    "lenient": {"CONFLICT"},
    "mid": {"CONFLICT", "UNCERTAIN"},
    "strict": {"CONFLICT", "UNCERTAIN", "UNVERIFIABLE"},
}


def verdict_for(run: dict, ver: dict | None, letter_key: str = "pred_forced") -> dict:
    L = run.get(letter_key) or ""
    if not ver or "options" not in ver or L not in ver["options"]:
        return {"status": "UNVERIFIABLE", "score": None}
    return ver["options"][L]


def decide(run: dict, ver: dict | None, policy: str, combine_with_b: bool = False) -> dict:
    """-> {'answered': bool, 'letter': str, 'correct': bool, 'status': str, 'score': float|None}"""
    v = verdict_for(run, ver)
    letter = run.get("pred_forced") or ""
    abstain = v["status"] in POLICIES[policy]
    if combine_with_b and run.get("abstained"):
        abstain = True
    return {"answered": not abstain and bool(letter), "letter": letter,
            "correct": letter == run["answer"], "status": v["status"], "score": v.get("score")}


def decide_b(run: dict) -> dict:
    letter = run.get("pred_forced") or ""
    return {"answered": not run.get("abstained") and bool(letter), "letter": letter,
            "correct": letter == run["answer"], "status": "ABSTAIN" if run.get("abstained") else "-",
            "score": None}


def decide_a(run: dict) -> dict:
    letter = run.get("pred_forced") or run.get("pred") or ""
    return {"answered": bool(letter), "letter": letter, "correct": letter == run["answer"],
            "status": "-", "score": None}


def rank_score(d: dict) -> float:
    """Ordering for risk-coverage curves: confirmed-high first, contradicted last; options the
    verifier cannot check sit at 0 (neutral)."""
    return 0.0 if d.get("score") is None else float(d["score"])
