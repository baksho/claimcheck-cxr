"""Verify a multiple-choice answer (ChestAgentBench format) with the specialists.

The chosen option is turned into atomic claims (with the question stem as context where the
option alone says nothing checkable), every claim is checked on every image that passes the
frontal-CXR guard, and the option gets one status:

  VERIFIED      every checkable claim confirmed on every frontal image
  CONFLICT      some claim confidently contradicted by the specialists
  UNCERTAIN     checkable, but specialists split / near threshold / images disagree
  UNVERIFIABLE  nothing in the option is checkable (no frontal CXR, finding outside the
                vocabulary, negated question, ...)

It also returns a continuous support score (for risk-coverage curves): the weakest claim's
signed margin from the operating point, averaged over images; None if unverifiable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

from .claims import Claim, extract_claims
from .findings import VERIFIABLE
from .guard import check as guard_check
from .specialists import analyse
from .verify import Policy, verify_claim, specialist_presence

OPTION_RE = re.compile(r"^\s*\(?([A-F])[\).:]\s*(.+)$")
NEGATED_STEM = re.compile(r"\b(?:not|except|least|incorrect|false|untrue)\b", re.I)
YES_NO = re.compile(r"^\s*(yes|no)\b", re.I)
GLOBAL_NORMAL = re.compile(r"^\s*(?:no (?:acute )?(?:abnormalit(?:y|ies)|(?:acute )?cardiopulmonary (?:process|disease|abnormality)|significant (?:abnormality|findings?))"
                           r"|normal (?:chest )?(?:study|radiograph|x-?ray|examination|findings)|unremarkable(?: study| chest radiograph)?)\s*\.?\s*$", re.I)
# "normal study" is checked as: none of the common acute findings is present
NORMAL_IMPLIES_ABSENT = ("pneumothorax", "pleural effusion", "consolidation", "cardiomegaly", "edema", "lung opacity")
SIDE_ONLY = re.compile(r"^\s*(?:the\s+)?(left|right|bilateral|both)(?:\s+(?:side|lung|hemithorax))?\s*\.?$", re.I)


def parse_question(question: str) -> tuple[str, dict]:
    stem, opts = [], {}
    for line in question.split("\n"):
        m = OPTION_RE.match(line)
        if m:
            opts[m.group(1)] = m.group(2).strip()
        elif not opts:
            stem.append(line)
    return "\n".join(stem).strip(), opts


def option_claims(stem: str, option: str) -> tuple[list[Claim], str]:
    """-> (claims, how). Claims include unverifiable findings (kept for the audit trail)."""
    claims = extract_claims(option)
    if any(c.finding in VERIFIABLE for c in claims):
        return claims, "option text"
    if GLOBAL_NORMAL.match(option):
        return [Claim(f, False, None, None, option) for f in NORMAL_IMPLIES_ABSENT if f in VERIFIABLE], "normal study"
    stem_claims = [c for c in extract_claims(stem) if c.finding in VERIFIABLE]
    if not stem_claims:
        return claims, "nothing checkable"
    m = YES_NO.match(option)
    if m:
        present = m.group(1).lower() == "yes"
        return [Claim(c.finding, present, c.laterality, None, f"{stem} -> {option}") for c in stem_claims], "yes/no on stem"
    m = SIDE_ONLY.match(option)
    if m:
        side = {"both": "bilateral"}.get(m.group(1).lower(), m.group(1).lower())
        return [Claim(c.finding, True, side, None, f"{stem} -> {option}") for c in stem_claims], "side on stem"
    return claims, "nothing checkable"


@dataclass
class OptionVerdict:
    status: str
    reason: str
    score: Optional[float]
    how: str
    claims: list = field(default_factory=list)      # per claim: dict with per-image verdicts
    guard: dict = field(default_factory=dict)       # image -> guard result
    notes: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def verify_option(image_paths: list[str], question: str, letter: str,
                  P: Optional[Policy] = None) -> OptionVerdict:
    P = P or Policy()
    stem, opts = parse_question(question)
    if letter not in opts:
        return OptionVerdict("UNVERIFIABLE", f"answer '{letter}' not among parsed options", None, "-")
    if NEGATED_STEM.search(stem):
        return OptionVerdict("UNVERIFIABLE", "negated question (NOT/EXCEPT/least): option claims would be inverted",
                             None, "-")
    guard = {p: guard_check(p) for p in image_paths}
    frontal = [p for p, g in guard.items() if g.ok]
    claims, how = option_claims(stem, opts[letter])
    gd = {p: g.to_dict() for p, g in guard.items()}
    checkable = [c for c in claims if c.finding in VERIFIABLE]
    notes = []
    if not checkable:
        return OptionVerdict("UNVERIFIABLE", "no finding the specialists cover", None, how,
                             [c.to_dict() for c in claims], gd)
    if not frontal:
        return OptionVerdict("UNVERIFIABLE", "no image passed the frontal-CXR guard", None, how,
                             [c.to_dict() for c in claims], gd)
    if any(c.change for c in checkable):
        notes.append("change wording not checked (image order unknown); presence checked instead")

    claim_rows, statuses, supports = [], [], []
    for c in checkable:
        c0 = Claim(c.finding, c.present if c.change != "resolved" else False, c.laterality, None, c.text)
        per_img, sup = [], []
        for p in frontal:
            v = verify_claim(c0, analyse(p), None, P)
            _, ev = specialist_presence(analyse(p), c.finding, P)
            s = (ev["mean"] - 0.5) * (1 if c0.present else -1)
            sup.append(s)
            per_img.append({"image": p, "status": v.status, "conflict": v.conflict, "reason": v.reason,
                            "mean": ev["mean"], "votes": f"{ev['votes_pos']}/{ev['n_models']}",
                            "ctr": ev.get("ctr")})
        if all(x["status"] == "VERIFIED" for x in per_img):
            st = "VERIFIED"
        elif any(x["conflict"] for x in per_img) and not any(x["status"] == "VERIFIED" for x in per_img):
            st = "CONFLICT"
        else:
            st = "UNCERTAIN"
        statuses.append(st)
        supports.append(float(np.mean(sup)))
        claim_rows.append({**c.to_dict(), "status": st, "per_image": per_img})
    claim_rows += [{**c.to_dict(), "status": "UNVERIFIABLE"} for c in claims if c.finding not in VERIFIABLE]

    if "CONFLICT" in statuses:
        status, reason = "CONFLICT", "specialists contradict: " + ", ".join(
            r["finding"] for r in claim_rows if r["status"] == "CONFLICT")
    elif all(s == "VERIFIED" for s in statuses):
        status, reason = "VERIFIED", "all checkable claims confirmed"
    else:
        status, reason = "UNCERTAIN", "specialists unsure on: " + ", ".join(
            r["finding"] for r in claim_rows if r["status"] == "UNCERTAIN")
    return OptionVerdict(status, reason, round(min(supports), 4), how, claim_rows, gd, notes)
