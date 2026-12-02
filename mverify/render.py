"""HTML / image rendering shared by the Gradio app and the static report."""
from __future__ import annotations

import base64
import html
import io

import numpy as np
from PIL import Image

from .specialists import ImageAnalysis, analyse

CSS = """
.tv{--surface:#ffffff;--text:#191919;--muted:#666666;--line:#e3e3e3;--good:#0aac23;--warn:#fbb315;
  --serious:#f18a59;--crit:#dc3c3d;--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;
  font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif;color:var(--text)}
@media (prefers-color-scheme:dark){.tv{--surface:#191919;--text:#efefef;--muted:#9c9c9c;--line:#333;
  --s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05}}
.tv table{border-collapse:collapse;width:100%;margin:6px 0 12px}
.tv th,.tv td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
.tv th{color:var(--muted);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.03em}
.tv .badge{display:inline-flex;gap:4px;align-items:center;font-weight:600;font-size:12px;white-space:nowrap}
.tv .dot{width:9px;height:9px;border-radius:50%;display:inline-block}
.tv .decision{border-left:4px solid var(--line);padding:8px 12px;margin:8px 0 12px;background:color-mix(in srgb,var(--line) 30%,transparent);border-radius:4px}
.tv .muted{color:var(--muted)} .tv code{font-size:12px}
.tv details{margin:4px 0 10px} .tv summary{cursor:pointer;color:var(--muted)}
"""

BADGE = {
    "VERIFIED": ("✓", "var(--good)", "Verified"),
    "ABSTAIN": ("–", "var(--warn)", "Abstain"),
    "CONFLICT": ("✕", "var(--crit)", "Abstain: conflict"),
    "UNVERIFIABLE": ("?", "var(--muted)", "No tool"),
    "OMISSION": ("!", "var(--serious)", "Missed by VLM"),
    "ANSWER": ("✓", "var(--good)", "ANSWER"),
    "PARTIAL": ("–", "var(--warn)", "PARTIAL"),
    "ABSTAINED": ("✕", "var(--crit)", "ABSTAIN"),
}


def badge(key):
    icon, col, lab = BADGE[key]
    return f'<span class="badge"><span class="dot" style="background:{col}"></span>{icon} {lab}</span>'


def overlay(a: ImageAnalysis, max_side=420) -> Image.Image:
    """X-ray with lung (patient-left / patient-right) and heart contours."""
    img = a.img512
    g = ((img - img.min()) / (np.ptp(img) + 1e-6) * 255).astype(np.uint8)
    rgb = np.stack([g] * 3, -1)
    cols = {"Right Lung": (37, 125, 224), "Left Lung": (0, 184, 148), "Heart": (244, 114, 48)}
    for name, c in cols.items():
        m = a.masks.get(name)
        if m is None:
            continue
        edge = (m ^ np.roll(m, 1, 0)) | (m ^ np.roll(m, 1, 1)) | (m ^ np.roll(m, 2, 0)) | (m ^ np.roll(m, 2, 1))
        rgb[edge] = c
    im = Image.fromarray(rgb)
    im.thumbnail((max_side, max_side))
    return im


def img_b64(im: Image.Image, q=82) -> str:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _claim_txt(c: dict) -> str:
    if c.get("present") is None:
        return f"<i>(not mentioned)</i> {html.escape(c['finding'])}"
    side = f"{c['laterality']} " if c.get("laterality") else ""
    chg = f" <span class='muted'>[{c['change']}]</span>" if c.get("change") else ""
    return ("" if c["present"] else "no ") + html.escape(side + c["finding"]) + chg


def _evidence_txt(ev: dict) -> str:
    p = ev.get("presence")
    if not p:
        return "<span class='muted'>–</span>"
    s = f"score {p['mean']:.2f} · {p['votes_pos']}/{p['n_models']} models positive"
    if "ctr" in p:
        s += f" · CTR {p['ctr']:.2f}"
    if "change" in ev and "delta" in ev["change"]:
        s += f"<br>Δ vs prior {ev['change']['delta']:+.2f} (noise band ±{ev['change']['threshold']:.2f})"
    if "side" in ev and "per_model_side" in ev["side"]:
        s += f"<br>side test: {', '.join(ev['side']['per_model_side'])}"
    return s


def result_html(r: dict) -> str:
    dkey = {"ANSWER": "ANSWER", "PARTIAL": "PARTIAL", "ABSTAIN": "ABSTAINED"}[r["decision"]]
    border = {"ANSWER": "var(--good)", "PARTIAL": "var(--warn)", "ABSTAIN": "var(--crit)"}[r["decision"]]
    rows = []
    for v in r["verdicts"]:
        key = "CONFLICT" if v.conflict and v.status == "ABSTAIN" else v.status
        rows.append(f"<tr><td>{_claim_txt(v.claim)}</td><td>{badge(key)}</td>"
                    f"<td>{html.escape(v.reason)}</td><td class='muted'>{_evidence_txt(v.evidence)}</td></tr>")
    raw = html.escape(r["vlm_raw"])
    return f"""<div class="tv">
<div class="decision" style="border-left-color:{border}">{badge(dkey)}<div style="margin-top:4px">{html.escape(r['final_answer'])}</div></div>
<table><tr><th>VLM claim</th><th>Verdict</th><th>Why</th><th>Specialist evidence</th></tr>{''.join(rows)}</table>
<details><summary>Raw VLM output ({html.escape(r['vlm'])})</summary><pre style="white-space:pre-wrap"><code>{raw}</code></pre></details>
</div>"""


def trajectory_svg(traj: dict, labels: list[str], findings=("lung opacity", "consolidation", "pleural effusion", "pneumothorax"),
                   W=560, H=260) -> str:
    """Ensemble score per visit, one line per finding, with the abstention band shaded."""
    padl, padr, padt, padb = 44, 120, 16, 34
    n = len(labels)
    X = lambda i: padl + (W - padl - padr) * (i / (n - 1) if n > 1 else 0.5)
    Y = lambda v: padt + (H - padt - padb) * (1 - v)
    cols = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)"]
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" style="max-width:{W}px" role="img" '
           f'aria-label="Ensemble score per visit for {", ".join(findings)}">']
    # abstention band 0.4-0.6 and the 0.5 operating point
    out.append(f'<rect x="{padl}" y="{Y(.6)}" width="{W - padl - padr}" height="{Y(.4) - Y(.6)}" fill="var(--line)" opacity=".55"/>')
    out.append(f'<text x="{padl + 4}" y="{Y(.04)}" font-size="10" fill="var(--muted)">shaded: uncertain band 0.4–0.6 (abstain zone)</text>')
    for v in (0, .25, .5, .75, 1):
        out.append(f'<line x1="{padl}" x2="{W - padr}" y1="{Y(v)}" y2="{Y(v)}" stroke="var(--line)" stroke-width="1"/>'
                   f'<text x="{padl - 6}" y="{Y(v) + 4}" text-anchor="end" font-size="11" fill="var(--muted)">{v:g}</text>')
    for i, lab in enumerate(labels):
        out.append(f'<text x="{X(i)}" y="{H - 12}" text-anchor="middle" font-size="11" fill="var(--muted)">{html.escape(lab)}</text>')
    ends = []
    for k, f in enumerate(findings):
        t = traj[f]
        pts = " ".join(f"{X(i)},{Y(v)}" for i, v in enumerate(t["scores"]))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{cols[k]}" stroke-width="2" stroke-linejoin="round"/>')
        for i, v in enumerate(t["scores"]):
            tip = f"{f} · {labels[i]}: score {v:.2f} ({t['presence'][i]})"
            if i:
                tip += f" · interval: {t['intervals'][i - 1]}"
            out.append(f'<circle cx="{X(i)}" cy="{Y(v)}" r="4.5" fill="{cols[k]}" stroke="var(--surface)" stroke-width="2">'
                       f'<title>{html.escape(tip)}</title></circle>'
                       f'<circle cx="{X(i)}" cy="{Y(v)}" r="12" fill="transparent"><title>{html.escape(tip)}</title></circle>')
        ends.append([Y(t["scores"][-1]), f, cols[k]])
    ends.sort()
    for j in range(1, len(ends)):                      # de-collide end labels
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + 13)
    for y, f, c in ends:
        out.append(f'<line x1="{X(n - 1) + 8}" x2="{X(n - 1) + 16}" y1="{y - 4}" y2="{y - 4}" stroke="{c}" stroke-width="2"/>'
                   f'<text x="{X(n - 1) + 20}" y="{y}" font-size="11" fill="var(--text)">{html.escape(f)}</text>')
    out.append("</svg>")
    return "".join(out)


def trajectory_table(traj: dict, labels: list[str]) -> str:
    rows = []
    for f, t in traj.items():
        cells = "".join(f"<td>{s:.2f} <span class='muted'>{p[:3]}</span></td>" for s, p in zip(t["scores"], t["presence"]))
        steps = " → ".join(t["intervals"])
        summ = t["summary"]
        key = "ABSTAIN" if summ.startswith("ABSTAIN") else "VERIFIED"
        summ = summ.replace("ABSTAIN (", "").rstrip(")") if key == "ABSTAIN" else summ
        emerg = f"interval {t['emergence_interval']}" if t["emergence_interval"] else t["emergence_note"]
        rows.append(f"<tr><td>{html.escape(f)}</td>{cells}<td>{html.escape(steps)}</td><td>{badge(key)} {html.escape(summ)}</td><td class='muted'>{emerg}</td></tr>")
    head = "".join(f"<th>{html.escape(l)}</th>" for l in labels)
    return (f"<table><tr><th>Finding</th>{head}<th>Per-interval (stage-wise)</th><th>Trajectory</th>"
            f"<th>Onset</th></tr>{''.join(rows)}</table>")
