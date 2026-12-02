"""Live app: verify a VLM's chest X-ray read against the specialists, on your own images.

  python app.py                    -> http://127.0.0.1:7860
  OPENAI_BASE_URL=http://localhost:11434/v1 MEDRAX_VLM_MODEL=qwen2.5vl:7b python app.py

Same look as the standalone demo page, and the same model connection as the Colab notebook:
any OpenAI-compatible server with a vision model (Ollama's /v1 endpoint, vLLM, LM Studio).
You can also paste a report produced elsewhere, or use the scripted reads for the bundled samples.
Runs on CPU; the specialists need ~370 MB of TorchXRayVision weights (downloaded once).
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
import warnings

import gradio as gr

from mverify.demo import static
from mverify.demo.export import SCRIPTED, make_case, make_longitudinal
from mverify.specialists import set_ensemble
from mverify.vlm import OpenAICompatVLM, ScriptedVLM, TextVLM

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
S = lambda f: os.path.join(HERE, "data", "samples", f)
VIEWS = ["not given", "PA", "AP", "AP Supine"]
SRC_SERVER, SRC_PASTE, SRC_SCRIPTED = "Model server (Ollama / vLLM)", "Paste a report", "Scripted reads (bundled samples)"
DEFAULT_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
DEFAULT_MODEL = os.getenv("MEDRAX_VLM_MODEL", "qwen2.5vl:7b")
SCRIPTED_KEYS = set(json.load(open(SCRIPTED))) - {"_about"}


def _check_backend():
    spec = importlib.util.spec_from_file_location("check_backend", os.path.join(HERE, "scripts", "check_backend.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check


def test_connection(url, model, key):
    try:
        r = _check_backend()(url, model.strip(), key or "local")
    except Exception as e:  # noqa: BLE001
        return static.message(f"Could not reach {url} ({e}). Is the server running (e.g. `ollama serve`)?", "muted")
    lines = [f"Vision: {'works' if r['vision_ok'] else 'failed'} ({r['vision_s']} s). {r['vision']}",
             f"Tool calls: {'work' if r['tools_ok'] else 'not produced'} ({r['tools_s']} s). "
             "This app does not need them; MedRAX on the benchmark does."]
    tag = ('<span class="tag good">Connected: the model reads images</span>' if r["vision_ok"] else
           '<span class="tag warn">The model did not answer an image question</span>')
    return ('<div class="mv"><div class="panel" style="padding:14px 18px">' + tag +
            "".join(f'<p class="small">{static.e(l)}</p>' for l in lines) + "</div></div>")


def _vlm(source, url, model, key, pasted):
    if source == SRC_SERVER:
        if not model.strip():
            raise ValueError("Enter a model tag, e.g. qwen2.5vl:7b (see `ollama list`).")
        return OpenAICompatVLM(model.strip(), url.strip(), key or "local"), "real", f"{model.strip()} read"
    if source == SRC_PASTE:
        if not pasted.strip():
            raise ValueError("Paste the VLM's report first.")
        return TextVLM(pasted), "reports", "Pasted report"
    return ScriptedVLM(SCRIPTED, "read"), "scripted", "Scripted read (written by Claude)"


def run_case(current, prior, v_prior, v_cur, question, source, url, model, key, pasted, ensemble, planted):
    if not current:
        return static.message("Add a current image first.")
    if source == SRC_SCRIPTED and os.path.basename(current) not in SCRIPTED_KEYS:
        return static.message("Scripted reads exist only for the bundled sample images (use the examples below). "
                              "For your own image, connect a model server or paste a report.")
    try:
        vlm, kind, label = _vlm(source, url, model, key, pasted)
    except ValueError as e:
        return static.message(str(e))
    set_ensemble(independent=ensemble.startswith("Independent"))
    views = (v_prior, v_cur) if prior and v_prior != VIEWS[0] and v_cur != VIEWS[0] else None
    case = make_case(current, prior or None, views, vlm, kind, label, planted=planted,
                     question=question or "What are the findings on this chest X-ray?")
    return static.case_html(case)


def run_series(files, views_txt, claim_text, ask_model, source, url, model, key, ensemble):
    paths = [f if isinstance(f, str) else f.name for f in (files or [])]
    if len(paths) < 2:
        return static.message("Add at least two visits, oldest first.")
    views = [v.strip() for v in views_txt.split(",")] if views_txt.strip() else None
    if views and len(views) != len(paths):
        return static.message(f"{len(views)} views given for {len(paths)} images; give one per image or none.")
    set_ensemble(independent=ensemble.startswith("Independent"))
    vlm, label = None, ""
    if ask_model and source == SRC_SERVER:
        try:
            vlm, _, label = _vlm(source, url, model, key, "")
        except ValueError as e:
            return static.message(str(e))
    L = make_longitudinal(paths, views, None, vlm, f"{label} (course summary)", None, "")
    if L is None:
        return static.message("At least one image did not pass the frontal chest radiograph check, so the series "
                              "was not analysed.")
    if claim_text.strip():
        from mverify.audit import verify_trajectory_claims as vtc
        L["claims"].append({"kind": "reports", "label": "Pasted statement about the course", "text": claim_text,
                            "verdicts": vtc(claim_text, L["trajectory"])})
    return static.long_html(L)


HEADER = """<div class="mv"><header class="top" style="border:0;background:none"><div class="top-in" style="padding:6px 0 0">
<h1>MedRAX, verified</h1>
<p>A vision-language model reads the X-ray. Independent specialist models check each claim it makes, and the agent
abstains where they disagree. Research prototype, not for clinical use.</p></div></header></div>"""

theme = gr.themes.Base(primary_hue="indigo", font=[gr.themes.Font(f) for f in ("system-ui", "Segoe UI", "Roboto", "sans-serif")],
                       radius_size="md")
try:
    theme = theme.set(body_background_fill="#edf1f4", body_background_fill_dark="#11171d",
                      block_background_fill="#ffffff", block_background_fill_dark="#1a2129",
                      block_border_color="#d5dce3", block_border_color_dark="#2c3640",
                      button_primary_background_fill="#2f4da0", button_primary_background_fill_hover="#243d82",
                      button_primary_text_color="#ffffff",
                      button_primary_background_fill_dark="#8ea6ec", button_primary_text_color_dark="#11171d")
except Exception:  # noqa: BLE001 - older Gradio without some of these variables
    pass
APP_CSS = static.css() + """
.gradio-container{max-width:1320px!important}
.mv{color:var(--ink)}
"""
_style = {"css": APP_CSS, "theme": theme}
_blocks_kw = {k: v for k, v in _style.items() if k in inspect.signature(gr.Blocks.__init__).parameters}
_launch_kw = {k: v for k, v in _style.items() if k not in _blocks_kw}

with gr.Blocks(title="MedRAX, verified", **_blocks_kw) as demo:
    gr.HTML(HEADER)
    with gr.Accordion("Model connection", open=True):
        with gr.Row():
            source = gr.Radio([SRC_SERVER, SRC_PASTE, SRC_SCRIPTED], value=SRC_SCRIPTED, label="Where the VLM text comes from")
            ensemble = gr.Radio(["Full (4 classifiers)", "Independent (3, excludes MedRAX's own classifier)"],
                                value="Full (4 classifiers)", label="Specialist ensemble")
        with gr.Row():
            url = gr.Textbox(DEFAULT_URL, label="Server URL (OpenAI-compatible, ends in /v1)")
            model = gr.Textbox(DEFAULT_MODEL, label="Model tag")
            key = gr.Textbox("local", label="API key (any text for Ollama)", type="password")
            test = gr.Button("Test connection")
        test_out = gr.HTML()
        test.click(test_connection, [url, model, key], test_out)

    with gr.Tab("Check a study"):
        with gr.Row():
            with gr.Column(scale=2):
                cur = gr.Image(type="filepath", label="Current image", height=280)
                pri = gr.Image(type="filepath", label="Prior image (optional, for change claims)", height=200)
                with gr.Row():
                    vp = gr.Dropdown(VIEWS, value=VIEWS[0], label="Prior view")
                    vc = gr.Dropdown(VIEWS, value=VIEWS[0], label="Current view")
                q = gr.Textbox("What are the findings on this chest X-ray?", label="Question to the VLM")
                pasted = gr.Textbox(lines=4, label="Pasted report (only for 'Paste a report')")
                planted = gr.Checkbox(True, label="Also show the planted-error read (bundled samples only)")
                go = gr.Button("Check the read", variant="primary")
            with gr.Column(scale=5):
                out = gr.HTML(static.message("Pick an example below or add your own image, then press Check the read."))
        go.click(run_case, [cur, pri, vp, vc, q, source, url, model, key, pasted, ensemble, planted], out)
        gr.Examples(
            examples=[
                [S("00000001_000.png"), None, VIEWS[0], VIEWS[0]],
                [S("covid-19-pneumonia-evolution-over-a-week-1-day3.jpg"),
                 S("covid-19-pneumonia-evolution-over-a-week-1-day0-PA.jpg"), "PA", "AP Supine"],
                [S("post-intubuation-pneumomediastium-and-pneumothorax-background-covid-19-pneumonia-day6-1.jpg"),
                 None, VIEWS[0], VIEWS[0]],
                [S("16747_3_1.jpg"), None, VIEWS[0], VIEWS[0]],
            ], inputs=[cur, pri, vp, vc], label="Bundled samples")

    with gr.Tab("Over time"):
        with gr.Row():
            with gr.Column(scale=2):
                files = gr.File(file_count="multiple", label="Visits, oldest first")
                vt = gr.Textbox(label="View per visit, comma-separated (optional)", placeholder="PA, AP Supine, AP Supine")
                ask = gr.Checkbox(True, label="Ask the model server to summarise the course")
                ct = gr.Textbox(lines=3, label="Or paste a statement about the course to check")
                go2 = gr.Button("Analyse the series", variant="primary")
            with gr.Column(scale=5):
                out2 = gr.HTML(static.message("Add two or more visits of one patient, oldest first."))
        go2.click(run_series, [files, vt, ct, ask, source, url, model, key, ensemble], out2)
        gr.Examples(
            examples=[[[S(f"covid-19-pneumonia-evolution-over-a-week-1-day{d}.jpg") for d in ["0-PA", "3", "4", "6"]],
                       "PA, AP Supine, AP Supine, AP Supine",
                       "Consolidation is new and progressively worsened. Pleural effusions have increased. No pneumothorax."]],
            inputs=[files, vt, ct], label="Bundled four-visit series")

if __name__ == "__main__":
    demo.launch(**_launch_kw)
