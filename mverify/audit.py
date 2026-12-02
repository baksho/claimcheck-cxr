"""The tool-verified agent.

Unlike a ReAct agent (MedRAX) where the LLM decides whether to call a tool, here
verification is mandatory and deterministic:

  VLM answer -> atomic claims -> every claim checked by specialists -> omission sweep
  -> keep only verified statements; abstain where VLM and specialists disagree.

Longitudinal mode (inspired by MI-CXR's finding that models fail at integrating evidence
across visits, and that describing each interval first helps): verify each interval
separately, then build the trajectory only from certified intervals, and abstain on the
global summary if any interval is uncertain.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .claims import Claim, parse_json_claims, extract_claims
from .findings import VERIFIABLE
from .specialists import analyse
from .verify import Policy, verify_claim, omission_sweep, decide, specialist_presence, specialist_change


def _strip(obj):
    """Drop numpy arrays (Grad-CAM maps) so results are JSON-serialisable."""
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if not isinstance(v, np.ndarray)}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


class VerifiedAgent:
    def __init__(self, vlm, policy: Optional[Policy] = None):
        self.vlm, self.P = vlm, policy or Policy()

    def run(self, current: str, prior: Optional[str] = None,
            question: str = "What are the findings on this chest X-ray?",
            views: Optional[tuple] = None) -> dict:
        """views: optional (prior_view, current_view), e.g. ("PA", "AP Supine")."""
        t0 = time.time()
        imgs = [prior, current] if prior else [current]
        raw = self.vlm.answer(question, imgs)
        claims: list[Claim] = parse_json_claims(raw)
        cur = analyse(current)
        pri = analyse(prior) if prior else None
        verdicts = [verify_claim(c, cur, pri, self.P, views) for c in claims]
        verdicts += omission_sweep(claims, cur, self.P)
        decision, why = decide(verdicts)
        verified = [v.safe_statement for v in verdicts if v.status == "VERIFIED"]
        final = (why if decision == "ABSTAIN" else
                 ("Verified findings: " + "; ".join(verified) + "." if verified else "No claim could be verified.")
                 + ("" if decision == "ANSWER" else " " + why))
        return {
            "vlm": self.vlm.name, "question": question, "current": current, "prior": prior,
            "vlm_raw": raw, "claims": [c.to_dict() for c in claims],
            "verdicts": verdicts,            # keep objects (CAM maps) for the UI
            "verdicts_json": _strip([v.to_dict() for v in verdicts]),
            "decision": decision, "final_answer": final,
            "views": views, "ctr": cur.ctr, "seconds": round(time.time() - t0, 1),
        }


def trajectory(paths: list[str], findings=None, P: Optional[Policy] = None,
               views: Optional[list] = None) -> dict:
    """Stage-wise longitudinal analysis over an ordered list of visits.
    views: optional projection per visit (PA / AP / AP Supine)."""
    P = P or Policy()
    findings = findings or ["lung opacity", "consolidation", "pleural effusion", "pneumothorax", "edema", "cardiomegaly"]
    an = [analyse(p) for p in paths]
    out = {}
    for f in findings:
        lab = VERIFIABLE[f]
        presence = [specialist_presence(a, f, P)[0] for a in an]
        intervals = [specialist_change(an[i], an[i + 1], f, P,
                                       (views[i], views[i + 1]) if views else None)
                     for i in range(len(an) - 1)]
        steps = [s for s, _ in intervals]
        # event localisation: certified absent -> present transitions
        emerg = [i for i in range(len(an) - 1) if presence[i] == "absent" and presence[i + 1] == "present"]
        if "uncertain" in steps:
            k = steps.index("uncertain")
            summary = f"ABSTAIN (interval {k + 1}->{k + 2} uncertain)"
        elif all(s == "stable" for s in steps):
            summary = "stable"
        elif "better" not in steps:
            summary = "worsening"
        elif "worse" not in steps:
            summary = "improving"
        else:
            summary = "mixed: " + " then ".join(dict.fromkeys(s for s in steps if s != "stable"))
        out[f] = {
            "scores": [round(a.scores[lab].mean, 3) for a in an],
            "per_model": [{k.split("-")[-1]: round(v, 3) for k, v in a.scores[lab].valid.items()} for a in an],
            "presence": presence, "intervals": steps,
            "interval_evidence": [e for _, e in intervals],
            "emergence_interval": (emerg[0] + 1 if len(emerg) == 1 else None),
            "emergence_note": ("unique" if len(emerg) == 1 else "none certified" if not emerg else "ambiguous"),
            "summary": summary,
        }
    return out


def verify_trajectory_claims(text: str, traj: dict) -> list[dict]:
    """Check a VLM's global-course statements ('opacities progressively worsened') against
    the certified stage-wise trajectory."""
    res = []
    for c in extract_claims(text):
        t = traj.get(c.finding)
        if t is None:
            res.append({"claim": c.describe(), "status": "UNVERIFIABLE", "reason": "finding not tracked"})
            continue
        s = t["summary"]
        if c.change is None or c.change == "resolved":
            last = t["presence"][-1]
            ok = last == ("present" if c.present else "absent")
            res.append({"claim": c.describe(), "status": "VERIFIED" if ok else "ABSTAIN",
                        "reason": f"last visit: specialists say {last}"})
        elif s.startswith("ABSTAIN") and c.change != "new":
            res.append({"claim": c.describe(), "status": "ABSTAIN", "reason": s})
        elif c.change in ("worse", "better", "stable"):
            want = {"worse": "worsening", "better": "improving", "stable": "stable"}[c.change]
            ok = s == want
            res.append({"claim": c.describe(), "status": "VERIFIED" if ok else "ABSTAIN",
                        "reason": f"stage-wise trajectory: {s}"})
        elif c.change == "new":
            ok = t["emergence_interval"] is not None
            res.append({"claim": c.describe(), "status": "VERIFIED" if ok else "ABSTAIN",
                        "reason": f"emergence {t['emergence_note']}"
                                  + (f" at interval {t['emergence_interval']}" if ok else "")})
    return res
