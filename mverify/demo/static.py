"""Server-side rendering of a case / a series with the standalone page's look, for the live app.

Same markup and CSS as template.html, but no JavaScript (Gradio's HTML component does not run
scripts): claim rows expand with <details>, the outline toggle is a CSS checkbox, tooltips are
title attributes. The CSS is read from template.html and scoped under `.mv` so it cannot restyle
Gradio's own widgets.
"""
from __future__ import annotations

import functools
import html
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ICON = {"VERIFIED": "✓", "ABSTAIN": "?", "UNCERTAIN": "?", "CONFLICT": "✕", "OMISSION": "!", "UNVERIFIABLE": "–"}
WORD = {"VERIFIED": "Verified", "ABSTAIN": "Unconfirmed", "UNCERTAIN": "Unsure", "CONFLICT": "Contradicted",
        "OMISSION": "Missed by VLM", "UNVERIFIABLE": "No tool"}
DEC = {"ANSWER": ("✓", "Answers"), "PARTIAL": ("!", "Answers in part"), "ABSTAIN": ("✕", "Abstains"),
       "NOT_CHECKED": ("–", "Not checked")}
FCOL = {"lung opacity": "#257de0", "consolidation": "#f47230", "pleural effusion": "#00b894", "pneumothorax": "#f2a600"}
e = lambda x: html.escape(str(x if x is not None else ""))


def _scope(css: str, scope: str = ".mv") -> str:
    out, i = [], 0
    while i < len(css):
        j = css.find("{", i)
        if j < 0:
            break
        sel = css[i:j].strip()
        if sel.startswith("@media") or sel.startswith("@supports"):
            depth, k = 1, j + 1
            while depth:
                depth += {"{": 1, "}": -1}.get(css[k], 0)
                k += 1
            out.append(f"{sel}{{{_scope(css[j + 1:k - 1], scope)}}}")
            i = k
            continue
        k = css.find("}", j)
        body = css[j + 1:k]
        parts = []
        for s in sel.split(","):
            s = s.strip()
            if s in (":root", "html", "body"):
                parts.append(scope)
            elif s.startswith("*"):
                parts.append(f"{scope} {s}, {scope}")
            elif s:
                parts.append(f"{scope} {s}")
        out.append(f"{', '.join(parts)}{{{body}}}")
        i = k + 1
    return "\n".join(out)


EXTRA = """
.ledger details>summary{list-style:none}
.ledger details>summary::-webkit-details-marker{display:none}
.ledger details[open] .chev{transform:rotate(90deg)}
.ledger details[open] .detail{display:block}
.ctoggle:not(:checked) ~ .films img.ct{opacity:0}
.viewer .films{margin-bottom:0}
.case.app{grid-template-columns:minmax(240px,380px) minmax(0,1fr)}
.case.app .viewer{position:static}
"""


@functools.lru_cache(maxsize=1)
def css() -> str:
    t = open(os.path.join(HERE, "template.html"), encoding="utf-8").read()
    raw = re.search(r"<style>(.*?)</style>", t, re.S).group(1)
    raw = re.sub(r"/\*.*?\*/", "", raw, flags=re.S)
    return _scope(raw + EXTRA)


def chip(st, sm=False):
    return (f'<span class="chip {st}{" sm" if sm else ""}"><b aria-hidden="true">{ICON.get(st, "·")}</b>'
            f'{WORD.get(st, e(st))}</span>')


def _vstatus(v):
    return "CONFLICT" if v.get("conflict") and v["status"] != "OMISSION" else v["status"]


def gauge(ev, band):
    if not ev or ev.get("mean") is None:
        return '<div class="gauge none">no specialist score</div>'
    x = lambda v: max(0.0, min(1.0, v)) * 100
    pm = ev.get("per_model") or {}
    ticks = "".join(f'<span class="tick" style="left:{x(v):.1f}%"></span>' for v in pm.values())
    col = "var(--s1)" if ev["mean"] >= .5 + band else "var(--ink3)" if ev["mean"] <= .5 - band else "var(--warn)"
    title = f"Mean {ev['mean']:.2f}" + (f", {ev.get('votes_pos')}/{ev.get('n_models')} above threshold" if
                                         ev.get("n_models") else "") + "".join(f"\n{k}: {v:.2f}" for k, v in pm.items())
    return (f'<div class="gauge" title="{e(title)}"><span class="track"></span>'
            f'<span class="band" style="left:{x(.5 - band):.1f}%;width:{x(2 * band):.1f}%"></span>'
            f'<span class="thr" style="left:50%"></span>{ticks}'
            f'<span class="mean" style="left:{x(ev["mean"]):.1f}%;background:{col}"></span></div>')


def _claim_text(c):
    if c.get("present") is None:
        return e(c["finding"].capitalize())
    side = (c.get("laterality") + " ") if c.get("laterality") else ""
    chg = f" ({c['change']})" if c.get("change") else ""
    t = side + c["finding"] + chg
    return e(t[0].upper() + t[1:]) if c["present"] else "No " + e(side + c["finding"] + chg)


def _evidence(v):
    ev = v.get("evidence") or {}
    p, s, ch = ev.get("presence"), ev.get("side"), ev.get("change")
    h = f'<p class="reason">{e(v["reason"])}</p><dl class="kv">'
    if p:
        h += (f'<dt>Classifiers</dt><dd class="num">mean {p["mean"]:.2f} (0.50 is each model\'s threshold), '
              f'{p["votes_pos"]} of {p["n_models"]} above it</dd>')
        h += '<dt>Per model</dt><dd class="models num">' + "".join(
            f"<span>{e(k)} {x:.2f}</span>" for k, x in p["per_model"].items()) + "</dd>"
        h += f'<dt>Stability</dt><dd class="num">spread under small perturbations {p["tta_std"]:.3f}</dd>'
        if p.get("ctr") is not None:
            h += f'<dt>Segmenter</dt><dd class="num">cardiothoracic ratio {p["ctr"]:.2f}, reads as {e(p.get("segmenter"))}</dd>'
    if s:
        h += "<dt>Side test</dt><dd>" + (("mirror-swap, per classifier: " + ", ".join(map(e, s["per_model_side"])))
                                         if s.get("per_model_side") else e(s.get("why", ""))) + "</dd>"
    if ch and ch.get("delta") is not None:
        h += (f'<dt>Change</dt><dd class="num">score {ch["prior"]:.2f} → {ch["current"]:.2f} '
              f'(Δ {ch["delta"]:+.2f}, noise band ±{ch["threshold"]})' + (f'; {e(ch["why"])}' if ch.get("why") else "")
              + "</dd>")
    if v.get("safe_statement"):
        h += f'<dt>Agent may say</dt><dd>“{e(v["safe_statement"])}”</dd>'
    return h + "</dl>"


def _film(im):
    role = im["role"][0].upper() + im["role"][1:]
    return (f'<figure class="film"><img src="{im["img"]}" alt="{e(im["role"])} radiograph">'
            f'<img class="ct" src="{im["contours"]}" alt="">'
            f'<figcaption><span>{e(role)}{", " + e(im["view"]) if im.get("view") else ""}</span>'
            f'<span class="num">{"CTR %.2f" % im["ctr"] if im.get("ctr") is not None else ""}</span></figcaption></figure>')


def viewer(images, uid="v"):
    return (f'<div class="viewer"><input type="checkbox" class="ctoggle" id="ct-{uid}" checked hidden>'
            f'<div class="films {"two" if len(images) > 1 else ""}">{"".join(_film(i) for i in images)}</div>'
            f'<div class="controls"><label for="ct-{uid}" style="cursor:pointer">Outlines: right lung, left lung, heart '
            f'(click to toggle)</label><span class="key"><span><i style="background:#257de0"></i>right</span>'
            f'<span><i style="background:#00b894"></i>left</span><span><i style="background:#f47230"></i>heart</span>'
            f'</span></div></div>')


def run_panel(r, band=0.10):
    said = r.get("vlm_raw") or ""
    try:
        j = json.loads(re.search(r"\{[\s\S]*\}", said).group(0))
        said = j.get("report") or said
    except (AttributeError, ValueError, TypeError):
        pass
    who = {"injected": "VLM read with a planted error", "real": f"{r.get('vlm', '')} said",
           "reports": "Supplied report", "scripted": "Scripted VLM read"}.get(r["kind"], "VLM read")
    icon, word = DEC.get(r["decision"], ("·", r["decision"]))
    h = '<div class="panel">'
    if said:
        h += f'<div class="said"><div class="who">{e(who)}</div><blockquote>{e(said)}</blockquote></div>'
    h += (f'<div class="decision {r["decision"]}"><span class="icon" aria-hidden="true">{icon}</span>'
          f'<div><div class="big">{word}</div><div>{e(r["final_answer"])}</div></div></div><ul class="ledger">')
    if not r["verdicts"]:
        h += ('<li class="none">' + ("No VLM read was produced." if r["kind"] == "error" else
                                     "The specialists only check frontal chest radiographs."
                                     if r["decision"] == "NOT_CHECKED" else "No checkable claim was found in the VLM text.")
              + "</li>")
    for v in r["verdicts"]:
        what = (e(v["claim"]["finding"].capitalize()) + "<small>not mentioned by the VLM</small>"
                if v["status"] == "OMISSION" else _claim_text(v["claim"]))
        h += (f'<li><details><summary class="claimrow"><span class="what">{what}</span>{chip(_vstatus(v))}'
              f'{gauge((v.get("evidence") or {}).get("presence"), band)}<span class="chev" aria-hidden="true">›</span>'
              f'</summary><div class="detail">{_evidence(v)}</div></details></li>')
    return h + "</ul></div>"


def legend(band=0.10):
    return (f'<div class="legend"><div>{gauge({"mean": .72, "per_model": {"a": .66, "b": .7, "c": .75, "d": .79}}, band)}</div>'
            f'<div>Dot: mean specialist score. Ticks: each classifier. Line: the decision threshold. '
            f'Shaded: too close to call (±{band:.2f}). Click a claim for its evidence.</div></div>')


def case_html(case, band=0.10, uid="case"):
    runs = "".join((f'<h3 style="margin:18px 0 8px">{e(r["label"])}</h3>' if len(case["runs"]) > 1 else "")
                   + run_panel(r, band) for r in case["runs"])
    return (f'<div class="mv"><div class="case app"><div>{viewer(case["images"], uid)}'
            f'{"<p class=src>" + e(case["source"]) + "</p>" if case.get("source") else ""}</div>'
            f'<div>{runs}{legend(band)}</div></div></div>')


def line_chart(traj, labels):
    W, H, ml, mr, mt, mb = 560, 300, 40, 34, 16, 34
    iw, ih = W - ml - mr, H - mt - mb
    X = lambda i: ml + i * iw / max(1, len(labels) - 1)
    Y = lambda v: mt + (1 - v) * ih
    s = f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Specialist score per finding by visit">'
    s += f'<rect x="{ml}" y="{Y(.6)}" width="{iw}" height="{Y(.4) - Y(.6)}" fill="var(--warn-bg)"/>'
    for v in (0, .25, .5, .75, 1):
        dash = ' stroke-dasharray="4 3"' if v == .5 else ""
        s += (f'<line x1="{ml}" x2="{W - mr}" y1="{Y(v)}" y2="{Y(v)}" stroke="var(--{"ink3" if v == .5 else "rule"})"{dash}/>'
              f'<text x="{ml - 8}" y="{Y(v) + 4}" text-anchor="end">{v:.2f}</text>')
    for i, l in enumerate(labels):
        s += f'<text x="{X(i)}" y="{H - 10}" text-anchor="middle">{e(l)}</text>'
    s += f'<text x="{ml + 6}" y="{Y(.4) - 5}">too close to call</text>'
    for f, c in FCOL.items():
        if f not in traj:
            continue
        sc = traj[f]["scores"]
        s += f'<polyline points="{" ".join(f"{X(i)},{Y(v)}" for i, v in enumerate(sc))}" fill="none" stroke="{c}" stroke-width="2"/>'
        for i, v in enumerate(sc):
            s += (f'<circle cx="{X(i)}" cy="{Y(v)}" r="5" fill="{c}" stroke="var(--panel)" stroke-width="2">'
                  f'<title>{e(f)}, {e(labels[i])}: {v:.2f}, reads {e(traj[f]["presence"][i])}</title></circle>')
    s += "</svg>"
    key = "".join(f'<div><span class="dot" style="background:{c}"></span>{e(f)}</div>' for f, c in FCOL.items() if f in traj)
    return s + f'<div class="legend" style="margin-top:4px">{key}</div>'


def long_html(L):
    T, labels = L["trajectory"], L["labels"]
    short = [l.split(",")[0] for l in labels]
    strip = "".join(f'<figure><img src="{im["img"]}" alt="{e(im["role"])}"><img src="{im["contours"]}" alt="" '
                    f'style="position:absolute;inset:0;width:100%;opacity:.9"><figcaption>{e(im["role"])}</figcaption></figure>'
                    for im in L["images"])
    cols = max(2, min(len(labels), 6))
    rows = "".join(
        f"<tr><td>{e(f)}</td>" + "".join(f"<td>{chip('UNCERTAIN', True) if s == 'uncertain' else e(s)}</td>"
                                         for s in t["intervals"])
        + f"<td>{chip('UNCERTAIN', True) if t['summary'].startswith('ABSTAIN') else e(t['summary'])}</td></tr>"
        for f, t in T.items())
    head = "".join(f"<th>{e(short[i])} → {e(short[i + 1])}</th>" for i in range(len(labels) - 1))
    claims = ""
    for cr in L.get("claims", []):
        body = "".join(f'<tr><td style="padding-left:18px">{e(v["claim"])}</td><td>{chip(v["status"])}</td>'
                       f'<td class="muted">{e(v["reason"])}</td></tr>' for v in cr["verdicts"]) or \
            '<tr><td colspan="3" style="padding-left:18px" class="muted">No statement about a tracked finding was found.</td></tr>'
        claims += (f'<div class="panel" style="margin-top:20px"><div class="said"><div class="who">{e(cr["label"])}</div>'
                   f'<blockquote>{e(cr["text"])}</blockquote></div><table><thead><tr><th style="padding-left:18px">'
                   f'Claim about the course</th><th>Verdict</th><th>Why</th></tr></thead><tbody>{body}</tbody></table></div>')
    return (f'<div class="mv"><div class="strip" style="grid-template-columns:repeat({cols},1fr)">{strip}</div>'
            f'<div class="long"><div class="panel" style="padding:16px 18px"><h3>Specialist score by visit</h3>'
            f'{line_chart(T, short)}</div><div class="panel scroll" style="padding:16px 18px"><h3>Certified intervals</h3>'
            f'<table class="small"><thead><tr><th>Finding</th>{head}<th>Course</th></tr></thead><tbody>{rows}</tbody>'
            f'</table></div></div>{claims}</div>')


def message(text, kind="muted"):
    return f'<div class="mv"><div class="panel" style="padding:16px 18px"><p class="{kind}">{e(text)}</p></div></div>'
