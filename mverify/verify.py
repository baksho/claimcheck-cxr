"""Claim verification and the abstention policy.

Each claim gets a specialist opinion that is itself three-valued (present / absent /
uncertain). The VLM claim is kept only when the specialists confidently agree with it.
Disagreement -> abstain on that claim. Any direct VLM-vs-specialist conflict -> the whole
answer abstains and is referred for human review.

Thresholds are deliberately simple and live in Policy so they can be tuned / calibrated
on labelled data later (they are NOT calibrated here).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

from .claims import Claim
from .findings import VERIFIABLE, CRITICAL
from .specialists import ImageAnalysis, side_test


@dataclass
class Policy:
    margin: float = 0.10          # score must clear 0.5 +/- margin (0.5 = operating point)
    min_vote_frac: float = 0.75   # fraction of classifiers that must agree on the side of 0.5
    max_tta_std: float = 0.08     # above this the image is unstable under tiny perturbations
    ctr_hi: float = 0.55          # segmenter says cardiomegaly above, normal below ctr_lo
    ctr_lo: float = 0.48
    side_drop: float = 0.10       # score drop that counts as "removing this lung removed the finding"
    min_delta: float = 0.08       # smallest score change treated as real between visits
    omission_score: float = 0.70  # specialists flag an unmentioned finding above this
    omission_findings: tuple = ("pneumothorax", "pleural effusion", "consolidation",
                                "cardiomegaly", "edema", "lung opacity")


@dataclass
class Verdict:
    claim: dict
    status: str                     # VERIFIED | ABSTAIN | UNVERIFIABLE | OMISSION
    conflict: bool                  # True if a specialist confidently contradicts the VLM
    reason: str
    safe_statement: Optional[str]   # what the agent is willing to say, if anything
    evidence: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def specialist_presence(a: ImageAnalysis, finding: str, P: Policy) -> tuple[str, dict]:
    """-> ('present'|'absent'|'uncertain', evidence)."""
    lab = VERIFIABLE[finding]
    fs = a.scores[lab]
    pos, n = fs.votes
    ev = {"label": lab, "mean": round(fs.mean, 3), "votes_pos": pos, "n_models": n,
          "per_model": {k.split("-")[-1]: round(v, 3) for k, v in fs.valid.items()},
          "tta_std": round(fs.tta_std, 3)}
    reasons = []
    if n == 0:
        return "uncertain", {**ev, "why": "no classifier covers this label"}
    if fs.mean >= 0.5 + P.margin and pos / n >= P.min_vote_frac:
        cls = "present"
    elif fs.mean <= 0.5 - P.margin and (n - pos) / n >= P.min_vote_frac:
        cls = "absent"
    else:
        cls = "uncertain"
        reasons.append(f"classifiers split or near threshold (mean {fs.mean:.2f}, {pos}/{n} positive)")
    if fs.tta_std > P.max_tta_std:
        cls = "uncertain"
        reasons.append(f"unstable under small perturbations (TTA std {fs.tta_std:.2f})")
    # second, independent tool for cardiomegaly: segmenter-derived cardiothoracic ratio
    if finding == "cardiomegaly" and not np.isnan(a.ctr):
        seg = "present" if a.ctr >= P.ctr_hi else "absent" if a.ctr <= P.ctr_lo else "uncertain"
        ev["ctr"], ev["segmenter"] = round(a.ctr, 3), seg
        if cls != "uncertain" and seg != "uncertain" and seg != cls:
            reasons.append(f"classifier says {cls} but segmenter CTR {a.ctr:.2f} says {seg}")
            cls = "uncertain"
        elif cls != "uncertain" and seg == "uncertain":
            reasons.append(f"segmenter CTR {a.ctr:.2f} borderline; classifier decides")
    ev["why"] = "; ".join(reasons)
    return cls, ev


def _side_of(d: dict, P: Policy) -> str:
    dl, dr = d["drop_if_left_removed"], d["drop_if_right_removed"]
    if dl > P.side_drop and dr < P.side_drop / 2:
        return "left"
    if dr > P.side_drop and dl < P.side_drop / 2:
        return "right"
    if dl < P.side_drop / 2 and dr < P.side_drop / 2:
        return "bilateral"      # each lung alone sustains the finding
    return "uncertain"


def specialist_side(a: ImageAnalysis, finding: str, P: Policy) -> tuple[str, dict]:
    """Counterfactual mirror-swap test, per classifier; models must agree.
    Only meaningful once presence is confirmed. Uncalibrated heuristic: a side mismatch only
    withholds the side, it never counts as a hard conflict."""
    drops = side_test(a, VERIFIABLE[finding])
    if not drops:
        return "uncertain", {"why": "no classifier"}
    cats = [_side_of(d, P) for d in drops.values()]
    top = max(set(cats), key=cats.count)
    side = top if top != "uncertain" and cats.count(top) / len(cats) >= P.min_vote_frac else "uncertain"
    ev = {"per_model": {k.split("-")[-1]: {kk: round(vv, 3) for kk, vv in d.items()} for k, d in drops.items()},
          "per_model_side": cats}
    return side, ev


# AP / supine films magnify the heart and let effusions layer: comparisons across a
# projection change are unreliable for these
VIEW_SENSITIVE = {"cardiomegaly", "pleural effusion", "enlarged cardiomediastinum"}


def specialist_change(prior: ImageAnalysis, cur: ImageAnalysis, finding: str, P: Policy,
                      views: Optional[tuple] = None) -> tuple[str, dict]:
    """Interval change from per-model score deltas. -> worse|better|stable|uncertain."""
    lab = VERIFIABLE[finding]
    if views and views[0] and views[1] and views[0] != views[1] and finding in VIEW_SENSITIVE:
        return "uncertain", {"why": f"projection changed ({views[0]} -> {views[1]}); {finding} not comparable"}
    a, b = prior.scores[lab], cur.scores[lab]
    deltas = [b.per_model[w] - a.per_model[w] for w in a.per_model
              if not np.isnan(a.per_model[w]) and not np.isnan(b.per_model[w])]
    if not deltas:
        return "uncertain", {"why": "no classifier covers this label"}
    d = float(np.mean(deltas))
    noise = float(np.hypot(a.tta_std, b.tta_std))
    thr = max(P.min_delta, 2 * noise)
    ev = {"delta": round(d, 3), "threshold": round(thr, 3), "prior": round(a.mean, 3),
          "current": round(b.mean, 3), "per_model_delta": [round(x, 3) for x in deltas]}
    agree = lambda sign: sum((x > 0) == sign for x in deltas) / len(deltas) >= P.min_vote_frac
    if d > thr and agree(True):
        return "worse", ev
    if d < -thr and agree(False):
        return "better", ev
    if abs(d) < P.min_delta and max(abs(x) for x in deltas) < thr:
        return "stable", ev
    # no certified direction, but the certified state is the same at both ends
    sp, sc = specialist_presence(prior, finding, P)[0], specialist_presence(cur, finding, P)[0]
    if abs(d) <= thr and sp == sc != "uncertain":
        ev["why"] = f"no certified direction; {finding} {sc} at both visits"
        return "stable", ev
    ev["why"] = f"change {d:+.2f} within noise band {thr:.2f} or models disagree on direction"
    return "uncertain", ev


def verify_claim(c: Claim, cur: ImageAnalysis, prior: Optional[ImageAnalysis], P: Policy,
                 views: Optional[tuple] = None) -> Verdict:
    cd = c.to_dict()
    if c.finding not in VERIFIABLE:
        return Verdict(cd, "UNVERIFIABLE", False,
                       f"no specialist tool for '{c.finding}'; not repeated as fact", None)

    tool, ev = specialist_presence(cur, c.finding, P)
    asserted = "present" if c.present else "absent"
    if tool == "uncertain":
        return Verdict(cd, "ABSTAIN", False, f"specialists uncertain: {ev['why']}", None, {"presence": ev})
    if tool != asserted:
        return Verdict(cd, "ABSTAIN", True,
                       f"VLM says {asserted}, specialists say {tool} (mean score {ev['mean']:.2f}, "
                       f"{ev['votes_pos']}/{ev['n_models']} positive"
                       + (f", CTR {ev['ctr']:.2f}" if "ctr" in ev else "") + ")",
                       None, {"presence": ev})
    evidence = {"presence": ev}
    parts_ok, notes = [], []
    side_txt = ""

    if c.present and c.laterality:
        side, sev = specialist_side(cur, c.finding, P)
        evidence["side"] = sev
        if side == c.laterality:
            side_txt = f"{side} "
            parts_ok.append("side")
        elif side == "uncertain":
            notes.append(f"side '{c.laterality}' not confirmed (mirror-swap test inconclusive: {sev.get('per_model_side')})")
        else:
            notes.append(f"side '{c.laterality}' not confirmed: mirror-swap test suggests {side}")

    chg_txt = ""
    if c.change:
        if prior is None:
            notes.append(f"change '{c.change}' needs a prior image; none given")
        else:
            ch, cev = specialist_change(prior, cur, c.finding, P, views)
            evidence["change"] = cev
            prior_tool, pev = specialist_presence(prior, c.finding, P)
            evidence["prior_presence"] = pev
            expected = {"new": ("absent", "present"), "resolved": ("present", "absent")}
            if "projection changed" in cev.get("why", ""):
                notes.append(f"change '{c.change}' not checkable: {cev['why']}")
            elif c.change in expected:
                ok = (prior_tool, tool) == expected[c.change]
                if ok:
                    chg_txt = f" ({c.change})"
                    parts_ok.append("change")
                else:
                    notes.append(f"'{c.change}' needs {expected[c.change][0]}->{expected[c.change][1]}; "
                                 f"specialists: prior {prior_tool}, current {tool}")
            elif ch == c.change:
                chg_txt = {"worse": " (worse than prior)", "better": " (better than prior)", "stable": " (unchanged)"}[ch]
                parts_ok.append("change")
            else:
                notes.append(f"VLM says {c.change}, specialists say {ch} (score delta {cev['delta']:+.2f})")

    core = (f"{side_txt}{c.finding}{chg_txt}" if c.present
            else (f"{c.finding} resolved" if c.change == "resolved" and chg_txt else f"no {c.finding}"))
    if notes:
        hard = any("specialists say" in n for n in notes)   # side mismatches are soft
        return Verdict(cd, "ABSTAIN", hard,
                       "presence confirmed, but " + "; ".join(notes),
                       core + (" (other details unconfirmed)" if c.present else ""), evidence)
    return Verdict(cd, "VERIFIED", False, "specialists agree" + (f" incl. {', '.join(parts_ok)}" if parts_ok else ""),
                   core, evidence)


def omission_sweep(claims: list[Claim], cur: ImageAnalysis, P: Policy) -> list[Verdict]:
    """Findings the specialists strongly detect that the VLM never mentioned."""
    mentioned = {c.finding for c in claims}
    out = []
    for f in P.omission_findings:
        if f in mentioned:
            continue
        tool, ev = specialist_presence(cur, f, P)
        if tool == "present" and ev["mean"] >= P.omission_score:
            out.append(Verdict({"finding": f, "present": None}, "OMISSION", f in CRITICAL,
                               f"VLM did not mention {f}; specialists score it {ev['mean']:.2f} "
                               f"({ev['votes_pos']}/{ev['n_models']} positive)", None, {"presence": ev}))
    return out


def decide(verdicts: list[Verdict]) -> tuple[str, str]:
    """Report-level decision: any VLM-vs-specialist conflict, or an unconfirmed critical
    finding, means the agent does not answer."""
    conflicts = [v.claim.get("finding") for v in verdicts if v.conflict]
    crit = [v.claim.get("finding") for v in verdicts
            if v.status in ("ABSTAIN", "OMISSION") and not v.conflict and v.claim.get("finding") in CRITICAL]
    if conflicts or crit:
        parts = []
        if conflicts:
            parts.append("the VLM and the specialists disagree on " + ", ".join(dict.fromkeys(conflicts)))
        if crit:
            parts.append("critical finding(s) could not be confirmed either way: " + ", ".join(dict.fromkeys(crit)))
        return "ABSTAIN", "Not answering: " + "; ".join(parts) + ". Refer to a radiologist."
    if any(v.status in ("ABSTAIN", "UNVERIFIABLE", "OMISSION") for v in verdicts):
        return "PARTIAL", "Other statements could not be confirmed and are withheld."
    return "ANSWER", "Every claim was confirmed by the specialists."
