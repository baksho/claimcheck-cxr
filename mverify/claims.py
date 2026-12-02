"""Turn VLM output into atomic, checkable claims.

Deterministic on purpose: the extractor is the one part of the pipeline that must not
hallucinate, so it is a small rule-based parser (finding vocabulary + NegEx-style
negation scope + laterality + change words), not another LLM call.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from typing import Optional

from .findings import SYNONYMS

NEG_CUES = r"\b(?:no|not|without|negative for|free of|absence of|absent|resolved|clear of|ruled out|rules out|unremarkable)\b"
SCOPE_BREAK = r"[.;:\n]|\bbut\b|\bhowever\b|\balthough\b|\bwhich\b|\bexcept\b"
CHANGE_WORDS = [
    (r"\bresolv(?:ed|ing|ution)\b|\bno longer\b|\bcleared\b", "resolved"),
    (r"\bnew(?:ly)?\b|\binterval development\b|\bappeared\b|\bemerg\w*", "new"),
    (r"\bincreas\w*|\bworse\b|\bworsen\w*|\bprogress\w*|\benlarg\w*|\bextend\w*|\bmore (?:extensive|prominent|dense)\b", "worse"),
    (r"\bdecreas\w*|\bimprov\w*|\bdiminish\w*|\bsmaller\b|\bless (?:extensive|prominent|dense)\b|\bregress\w*", "better"),
    (r"\bunchanged\b|\bstable\b|\bpersist\w*|\bno (?:significant |interval )?change\b|\bsimilar\b", "stable"),
]
# phrases that assert a finding is absent without using a negation cue
NORMAL_PHRASES = [
    (r"\bheart size (?:is |appears |remains )?(?:normal|within normal limits)\b|\bnormal (?:heart size|cardiac silhouette|cardiac size)\b|\bcardiac silhouette (?:is )?(?:normal|unremarkable)\b", "cardiomegaly"),
    (r"\blungs? (?:are |is |appear |remain )?clear\b|\bclear lungs?\b", "lung opacity"),
]
_SYN = [(re.compile(r"\b(?:" + pat + r")\b", re.I), canon) for pat, canon in SYNONYMS]


@dataclass
class Claim:
    finding: str                      # canonical name (see findings.py)
    present: bool                     # what the VLM asserts
    laterality: Optional[str] = None  # left | right | bilateral | None (patient side)
    change: Optional[str] = None      # new | worse | better | stable | resolved | None
    text: str = ""                    # source sentence, for the audit trail

    def describe(self) -> str:
        side = f"{self.laterality} " if self.laterality else ""
        if self.change == "resolved":
            return f"{side}{self.finding} has resolved"
        if not self.present:
            return f"no {side}{self.finding}"
        chg = {"new": " (new)", "worse": " (worse vs prior)", "better": " (better vs prior)",
               "stable": " (unchanged vs prior)"}.get(self.change or "", "")
        return f"{side}{self.finding}{chg}"

    def to_dict(self):
        return asdict(self)


def _laterality(window: str) -> Optional[str]:
    w = window.lower()
    if re.search(r"\bbilateral(?:ly)?\b|\bboth (?:sides|lungs|bases|hemithoraces)\b|\bleft and right\b|\bright and left\b", w):
        return "bilateral"
    has_l, has_r = bool(re.search(r"\bleft\b", w)), bool(re.search(r"\bright\b", w))
    if has_l and has_r:
        return "bilateral"
    return "left" if has_l else "right" if has_r else None


def _change(window: str) -> Optional[str]:
    for pat, lab in CHANGE_WORDS:
        if re.search(pat, window, re.I):
            return lab
    return None


def extract_claims(text: str) -> list[Claim]:
    """Rule-based extraction from free text. One claim per (finding, sentence)."""
    claims: list[Claim] = []
    for sent in re.split(r"(?<=[.!?\n])\s+", text.strip()):
        if not sent.strip():
            continue
        mentions = []
        for rx, canon in _SYN:
            for m in rx.finditer(sent):
                # skip spans already claimed by an earlier (more specific) pattern
                if any(m.start() < e and s < m.end() for s, e, _ in mentions):
                    continue
                mentions.append((m.start(), m.end(), canon))
        for pat, canon in NORMAL_PHRASES:
            if re.search(pat, sent, re.I):
                claims.append(Claim(canon, False, None, None, sent.strip()))
        mentions.sort()
        for i, (s, e, canon) in enumerate(mentions):
            # scope = from last scope break before the mention to the next one after it
            breaks_before = [b.end() for b in re.finditer(SCOPE_BREAK, sent[:s], re.I)]
            scope_start = breaks_before[-1] if breaks_before else 0
            nb = re.search(SCOPE_BREAK, sent[e:], re.I)
            scope_end = e + nb.start() if nb else len(sent)
            before = sent[scope_start:s]
            after = sent[e:scope_end]
            negated = bool(re.search(NEG_CUES, before, re.I))
            # "effusion has resolved" / "pneumothorax is no longer seen"
            resolved_after = bool(re.search(r"\bresolv\w*|\bno longer\b|\bcleared\b", after, re.I))
            # laterality/change: words just before (since previous mention) and shortly after
            prev_end = max(scope_start, mentions[i - 1][1] if i else 0)
            nxt_start = mentions[i + 1][0] if i + 1 < len(mentions) else len(sent)
            win = sent[prev_end:min(scope_end, nxt_start, e + 40)]
            # change words are looked for around the mention, not inside it ("enlarged heart" is a
            # finding, not a worsening)
            chg = _change(sent[prev_end:s] + " | " + sent[e:min(scope_end, nxt_start, e + 40)])
            if resolved_after or chg == "resolved":
                claims.append(Claim(canon, False, _laterality(win), "resolved", sent.strip()))
            else:
                claims.append(Claim(canon, not negated, _laterality(win),
                                    None if negated else chg, sent.strip()))
    return _dedupe(claims)


def _dedupe(claims: list[Claim]) -> list[Claim]:
    seen, out = set(), []
    for c in claims:
        k = (c.finding, c.present, c.laterality, c.change)
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def normalise_finding(name: str) -> str:
    for rx, canon in _SYN:
        if rx.search(name):
            return canon
    return name.strip().lower()


def parse_json_claims(raw: str) -> list[Claim]:
    """Parse the structured output we ask the VLM for. Falls back to free-text extraction."""
    m = re.search(r"\{.*\}|\[.*\]", raw, re.S)
    try:
        obj = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        obj = None
    items = obj.get("findings", obj.get("claims", [])) if isinstance(obj, dict) else obj
    if not isinstance(items, list) or not items:
        return extract_claims(raw)
    out = []
    for it in items:
        if not isinstance(it, dict) or "finding" not in it:
            continue
        lat = (it.get("laterality") or it.get("side") or None)
        lat = lat.lower() if isinstance(lat, str) and lat.lower() in {"left", "right", "bilateral"} else None
        chg = it.get("change")
        chg = chg.lower() if isinstance(chg, str) and chg.lower() in {"new", "worse", "better", "stable", "resolved"} else None
        present = it.get("present", True)
        if isinstance(present, str):
            present = present.strip().lower() in {"true", "yes", "present"}
        out.append(Claim(normalise_finding(str(it["finding"])), bool(present), lat, chg,
                         json.dumps(it)))
    return _dedupe(out)
