"""Run demo cases and write demo_data.json for the standalone HTML (mverify.demo.build).

Which images:
  (default)            the bundled public samples, with a four-visit series for the "Over time" view
  --images DIR         every image in DIR becomes a case. Optional DIR/cases.json pairs priors,
                       sets titles/views/sources and defines a series (see README)
Where the VLM text comes from:
  --vlm openai --model qwen2.5vl:7b --base-url http://localhost:11434/v1   a real model (Ollama/vLLM)
  --vlm reports --reports reports.json   {"file.png": "report text", ...} from any VLM, pasted
  --vlm scripted                         Claude-written reads (bundled samples only; labelled)
Bundled samples also get a scripted "planted error" read, labelled as such, to show the verifier
catching a deliberate mistake (--no-planted to drop it).

--bench-examples adds worked ChestAgentBench questions (with --bench-*). ChestAgentBench is built
from Eurorad cases; the page then carries a CC BY-NC-SA 4.0 attribution notice, so a page or repo
that includes them must stay non-commercial and be shared under the same licence.
"""
from __future__ import annotations

import argparse
import base64
import datetime
import io
import json
import os
import warnings

import numpy as np
from PIL import Image

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S = lambda f: os.path.join(ROOT, "data", "samples", f)
SCRIPTED = os.path.join(ROOT, "data", "scripted_reports.json")
QUESTION = "What are the findings on this chest X-ray?"

CASES = [
    dict(id="nih-cardiomegaly", title="Enlarged heart", subtitle="NIH ChestX-ray14, single study",
         current="00000001_000.png", prior=None, views=None,
         source="NIH ChestX-ray14 image 00000001_000 (TorchXRayVision test image). Dataset label: cardiomegaly."),
    dict(id="diffuse-opacities", title="Diffuse bilateral opacities", subtitle="TorchXRayVision test image",
         current="16747_3_1.jpg", prior=None, views=None, source="TorchXRayVision test image 16747_3_1."),
    dict(id="covid-interval", title="COVID-19 pneumonia, day 0 → day 3", subtitle="Prior + current, PA → AP supine",
         current="covid-19-pneumonia-evolution-over-a-week-1-day3.jpg",
         prior="covid-19-pneumonia-evolution-over-a-week-1-day0-PA.jpg", views=("PA", "AP Supine"),
         source="covid-chestxray-dataset, patient 117 (Radiopaedia rID 75264, Dr Edgar Lorente, CC BY-NC-SA). "
                "Day-0 note: lungs clear."),
    dict(id="pneumothorax-day6", title="Post-intubation pneumothorax / pneumomediastinum", subtitle="ICU film, day 6",
         current="post-intubuation-pneumomediastium-and-pneumothorax-background-covid-19-pneumonia-day6-1.jpg",
         prior=None, views=None,
         source="covid-chestxray-dataset, patient 142 (Radiopaedia rID 75526, Dr M. Imran Khan, CC BY-NC-SA)."),
]
TRAJ_FILES = [f"covid-19-pneumonia-evolution-over-a-week-1-day{d}.jpg" for d in ["0-PA", "3", "4", "6"]]
TRAJ_VIEWS = ["PA", "AP Supine", "AP Supine", "AP Supine"]
TRAJ_LABELS = ["Day 0, PA", "Day 3, AP", "Day 4, AP", "Day 6, AP"]
TRAJ_CLAIM_SCRIPTED = ("Consolidation is new and progressively worsened. Pleural effusions have increased. "
                       "No pneumothorax.")


def _jpeg(arr_or_img, side=512, q=84):
    im = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    im = im.convert("RGB")
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _contours(a, side=512):
    """Transparent PNG with lung/heart outlines (toggle-able layer in the UI)."""
    h, w = a.img512.shape
    rgba = np.zeros((h, w, 4), np.uint8)
    cols = {"Right Lung": (37, 125, 224), "Left Lung": (0, 184, 148), "Heart": (244, 114, 48)}
    for name, c in cols.items():
        m = a.masks.get(name)
        if m is None:
            continue
        e = (m ^ np.roll(m, 2, 0)) | (m ^ np.roll(m, 2, 1)) | (m ^ np.roll(m, -2, 0)) | (m ^ np.roll(m, -2, 1))
        rgba[e] = (*c, 255)
    im = Image.fromarray(rgba, "RGBA")
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _image_entry(path, role, view=None):
    from ..specialists import analyse
    from ..guard import check
    a = analyse(path)
    g = ((a.img512 - a.img512.min()) / (np.ptp(a.img512) + 1e-6) * 255).astype(np.uint8)
    gr = check(path)
    return {"role": role, "view": view, "file": os.path.basename(path), "img": _jpeg(g), "contours": _contours(a),
            "ctr": None if np.isnan(a.ctr) else round(float(a.ctr), 3),
            "guard": {"ok": gr.ok, "reasons": gr.reasons, "ae_err": round(gr.ae_err, 4)}}


class ReportsVLM:
    """Reports produced elsewhere, keyed by the current image's file name."""
    def __init__(self, table: dict, name: str = "supplied reports"):
        self.table, self.name = table, name

    def answer(self, question, image_paths):
        key = os.path.basename(image_paths[-1])
        if key not in self.table:
            raise KeyError(f"no report for {key} in the reports file")
        return self.table[key]


def _not_checked(reason):
    return {"kind": "guard", "label": "Not checked", "vlm": "", "vlm_raw": "", "decision": "NOT_CHECKED",
            "final_answer": reason, "verdicts": [], "seconds": 0}


def run_one(vlm, current, prior=None, views=None, kind="real", label="", question=QUESTION):
    """One VLM read verified against the specialists, in the demo's run format."""
    from ..audit import VerifiedAgent
    from ..guard import check
    bad = [(p, check(p)) for p in ([prior] if prior else []) + [current]]
    bad = [(p, g) for p, g in bad if not g.ok]
    if bad:
        return _not_checked("; ".join(f"{os.path.basename(p)} does not look like a frontal chest "
                                                       f"radiograph ({', '.join(g.reasons)})" for p, g in bad))
    try:
        r = VerifiedAgent(vlm).run(current, prior, question=question, views=views)
    except Exception as e:  # noqa: BLE001 - one bad case must not kill the export
        return {**_not_checked(f"The VLM call failed, so there was nothing to check ({type(e).__name__}: {e}). "
                               "Is the model server running and the model tag right?"), "label": label, "kind": "error"}
    return {"kind": kind, "label": label, "vlm": r["vlm"], "vlm_raw": r["vlm_raw"], "decision": r["decision"],
            "final_answer": r["final_answer"], "verdicts": r["verdicts_json"], "seconds": r["seconds"]}


def make_case(current, prior=None, views=None, vlm=None, kind="real", label="VLM read", title=None,
              subtitle="", source="", case_id=None, planted=True, question=QUESTION):
    """A case in the format the page renders: images (with outlines) + one or more verified runs."""
    from ..vlm import ScriptedVLM
    imgs = ([_image_entry(prior, "prior", views[0] if views else None)] if prior else []) \
        + [_image_entry(current, "current", views[1] if views else None)]
    runs = [run_one(vlm, current, prior, views, kind, label, question)] if vlm is not None else []
    table = json.load(open(SCRIPTED))
    key = os.path.basename(current)
    if planted and key in table and "injected" in table[key]:
        runs.append(run_one(ScriptedVLM(SCRIPTED, "injected"), current, prior, views, "injected",
                            "Planted error: " + table[key]["injected_error"], question))
    stem = os.path.splitext(key)[0]
    return {"id": case_id or stem, "title": title or stem, "subtitle": subtitle, "source": source,
            "images": imgs, "runs": runs}


def make_longitudinal(paths, views=None, labels=None, vlm=None, vlm_label="", scripted_claim=None, source=""):
    from ..audit import trajectory, verify_trajectory_claims
    from ..guard import check
    labels = labels or [f"Visit {i + 1}" + (f", {views[i]}" if views else "") for i in range(len(paths))]
    bad = [os.path.basename(p) for p in paths if not check(p).ok]
    if bad:
        print("series skipped: not frontal radiographs:", ", ".join(bad))
        return None
    traj = trajectory(paths, views=views)
    claims = []
    if vlm is not None:
        try:
            txt = vlm.answer(f"These are {len(paths)} chest X-rays of one patient in time order. "
                             "Summarise how the findings changed over the whole course.", paths)
            try:
                txt = json.loads(txt).get("report", txt)
            except (json.JSONDecodeError, AttributeError):
                pass
            claims.append({"kind": "real", "label": vlm_label or "VLM course summary", "text": txt,
                           "verdicts": verify_trajectory_claims(txt, traj)})
        except Exception as e:  # noqa: BLE001
            print("series VLM call failed:", e)
    if scripted_claim:
        claims.append({"kind": "scripted", "label": "Scripted course summary (written by Claude)",
                       "text": scripted_claim, "verdicts": verify_trajectory_claims(scripted_claim, traj)})
    return {"labels": labels, "views": views, "images": [_image_entry(p, l, v) for p, l, v in
                                                         zip(paths, labels, views or [None] * len(paths))],
            "trajectory": json.loads(json.dumps(traj, default=float)), "claims": claims, "source": source}


IMG_EXT = (".png", ".jpg", ".jpeg")


def folder_spec(d):
    """Cases (and an optional series) for a folder of images; DIR/cases.json overrides the defaults."""
    spec_path = os.path.join(d, "cases.json")
    spec = json.load(open(spec_path)) if os.path.exists(spec_path) else {}
    P = lambda f: f if os.path.isabs(f) else os.path.join(d, f)
    if spec.get("cases"):
        cases = [dict(current=P(c["current"]), prior=P(c["prior"]) if c.get("prior") else None,
                      views=tuple(c["views"]) if c.get("views") else None, title=c.get("title"),
                      subtitle=c.get("subtitle", ""), source=c.get("source", "")) for c in spec["cases"]]
    else:
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXT))
        if not files:
            raise SystemExit(f"no .png/.jpg images in {d}")
        cases = [dict(current=P(f), prior=None, views=None, title=None, subtitle="", source="") for f in files]
    series = spec.get("series")
    if series:
        series = {**series, "files": [P(f) for f in series["files"]]}
    return cases, series


def _bench_examples(data_dir, run_a, run_b, ver, n):
    from ..bench.common import load_metadata, qid, read_jsonl
    from ..bench.decide import decide
    from ..mc import parse_question
    rows = {qid(r): r for r in load_metadata(data_dir)}
    A = {r["question_id"]: r for r in read_jsonl(run_a)}
    B = {r["question_id"]: r for r in read_jsonl(run_b)} if run_b else {}
    V = {r["question_id"]: r for r in read_jsonl(ver)}
    # prefer informative cases: verifier caught a wrong answer, confirmed a right one, or was overruled
    def interest(q):
        d = decide(A[q], V.get(q), "mid")
        return (not d["answered"] and not d["correct"]) * 3 + (d["answered"] and d["status"] == "VERIFIED") * 2 \
            + (not d["answered"] and d["correct"]) * 1
    qs = sorted((q for q in A if q in V and q in rows and not V[q].get("error")), key=lambda q: (-interest(q), q))
    out = []
    for q in qs:
        if len(out) >= n:
            break
        r, stem_opts = rows[q], parse_question(rows[q]["question"])
        d = decide(A[q], V[q], "mid")
        try:
            imgs = [_image_entry(p, f"image {i + 1}") for i, p in enumerate(A[q]["images"])]
        except (OSError, ValueError, SyntaxError) as e:   # an image the loader cannot read: show another question
            print(f"skipping example {q}: {type(e).__name__}: {e}")
            continue
        out.append({"question_id": q, "stem": stem_opts[0], "options": stem_opts[1], "answer": r["answer"],
                    "categories": A[q].get("categories"), "a_pred": A[q].get("pred_forced"),
                    "b_pred": (B.get(q) or {}).get("pred"), "c": d, "verifier": V[q]["options"],
                    "images": imgs, "trace": (A[q].get("trace") or "")[-3000:]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", help="folder of your own X-rays (default: the bundled samples)")
    ap.add_argument("--vlm", choices=["scripted", "openai", "reports"], default="scripted")
    ap.add_argument("--model", default="")
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1"))
    ap.add_argument("--reports", help="JSON {file name: report text} for --vlm reports")
    ap.add_argument("--question", default=QUESTION)
    ap.add_argument("--no-planted", action="store_true", help="drop the scripted planted-error reads")
    ap.add_argument("--ensemble", choices=["full", "independent"], default="full")
    ap.add_argument("--bench-examples", "--private", dest="bench_examples", action="store_true",
                    help="include worked ChestAgentBench examples (CC BY-NC-SA 4.0 attribution is added)")
    ap.add_argument("--bench-data"), ap.add_argument("--bench-run-a"), ap.add_argument("--bench-run-b")
    ap.add_argument("--bench-ver"), ap.add_argument("--bench-n", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "demo_data.json"))
    a = ap.parse_args()

    from ..specialists import set_ensemble
    from ..vlm import OpenAICompatVLM, ScriptedVLM
    set_ensemble(independent=a.ensemble == "independent")
    if a.vlm == "openai":
        if not a.model:
            ap.error("--vlm openai needs --model")
        vlm, kind, label = OpenAICompatVLM(a.model, a.base_url), "real", f"{a.model} read"
    elif a.vlm == "reports":
        if not a.reports:
            ap.error("--vlm reports needs --reports file.json")
        vlm, kind, label = ReportsVLM(json.load(open(a.reports))), "reports", "Supplied report"
    else:
        vlm, kind, label = ScriptedVLM(SCRIPTED, "read"), "scripted", "Scripted read (written by Claude)"
    planted = not a.no_planted

    cases, longitudinal = [], None
    if a.images:
        specs, series = folder_spec(a.images)
        if a.vlm == "scripted":
            known = set(json.load(open(SCRIPTED)))
            missing = [os.path.basename(c["current"]) for c in specs if os.path.basename(c["current"]) not in known]
            if missing:
                ap.error(f"scripted reads exist only for the bundled samples; {len(missing)} image(s) have none "
                         f"(e.g. {missing[0]}). Use --vlm openai or --vlm reports.")
        for c in specs:
            print("case", os.path.basename(c["current"]), flush=True)
            cases.append(make_case(c["current"], c["prior"], c["views"], vlm, kind, label, c["title"],
                                   c["subtitle"], c["source"], planted=planted, question=a.question))
        if series:
            print("series", flush=True)
            longitudinal = make_longitudinal(series["files"], series.get("views"), series.get("labels"),
                                             vlm if a.vlm != "scripted" else None, f"{label} (course)",
                                             None, series.get("source", ""))
    else:
        for c in CASES:
            print("case", c["id"], flush=True)
            cases.append(make_case(S(c["current"]), S(c["prior"]) if c["prior"] else None, c["views"], vlm, kind,
                                   label, c["title"], c["subtitle"], c["source"], c["id"], planted, a.question))
        print("longitudinal", flush=True)
        longitudinal = make_longitudinal([S(f) for f in TRAJ_FILES], TRAJ_VIEWS, TRAJ_LABELS,
                                         vlm if a.vlm == "openai" else None, f"{a.model} course summary",
                                         TRAJ_CLAIM_SCRIPTED,
                                         "covid-chestxray-dataset, patient 117 (Radiopaedia rID 75264, CC BY-NC-SA).")

    bench = []
    if a.bench_examples and a.bench_data:
        bench = _bench_examples(a.bench_data, a.bench_run_a, a.bench_run_b, a.bench_ver, a.bench_n)
    commit = open(os.path.join(ROOT, "MEDRAX_COMMIT")).read().strip()
    data = {"meta": {"created": datetime.datetime.now().isoformat(timespec="seconds"),
                     "vlm": a.model if a.vlm == "openai" else a.vlm, "vlm_source": a.vlm,
                     "vlm_is_real": a.vlm == "openai", "ensemble": a.ensemble, "bench_examples": bool(bench),
                     "own_images": bool(a.images), "medrax_commit": commit},
            "cases": cases, "longitudinal": longitudinal, "bench_examples": bench}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(data, f, default=float)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB, {len(cases)} cases)")


if __name__ == "__main__":
    main()
