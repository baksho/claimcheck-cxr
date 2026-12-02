# cxr-second-reader

**A mandatory second reader for chest X-ray agents.** Every claim an agent makes is checked by independent specialist models, and the agent abstains where they disagree or cannot decide.

![license](https://img.shields.io/badge/code-Apache--2.0-blue) ![data](https://img.shields.io/badge/benchmark%20data-CC%20BY--NC--SA%204.0-lightgrey) ![python](https://img.shields.io/badge/python-3.13-informational) ![status](https://img.shields.io/badge/status-research%20prototype-orange)

> Research prototype. Not a medical device and not for clinical use.

<p align="center">
  <img src="docs/img/smoke-cases.png" alt="Demo page, Cases tab: a gemma4:e4b read is contradicted by the specialists and the agent abstains" width="900">
</p>

*The demo page built by the Stage 1 smoke run (`results/smoke/index.html`). The VLM text is a real `gemma4:e4b` read of the bundled sample image; the specialists contradict its "normal heart size" and the agent abstains. The four sample cases are a demo of the mechanism, not an evaluation. The benchmark numbers are in [Results](#results).*

---

## Why

[MedRAX](https://github.com/bowang-lab/MedRAX) (ICML 2025) is a chest X-ray agent: an LLM decides which imaging tools to call, then answers. The MedRAX paper names three limitations: conflicting tool outputs are not resolved, there is no uncertainty estimate, and the agent never abstains. Also, because the LLM *chooses* whether to call a tool, it can skip the one that would have caught its mistake.

This repo keeps MedRAX unchanged (pinned commit) and adds a **fixed, deterministic verifier** after the agent:

1. the answer is split into atomic claims (finding, present or absent, side, change over time);
2. specialist models that are separate from the agent check **every claim on every image**, whatever tools the agent chose to call;
3. the agent answers only what is confirmed, and **abstains** when the specialists contradict it or cannot decide.

## Overarching questions

1. Does a mandatory verifier raise **accuracy when answering** at an acceptable **coverage**, compared with the plain agent?
2. Is mandatory checking better than prompting the agent to **check itself** and abstain?
3. Is abstention **informative**, i.e. are withheld answers wrong more often than random withholding would give?
4. Does it matter that the verifier **shares a classifier** with the agent's own tool?
5. How much of the benchmark can a verifier built on 14 findings **touch at all**?

Details and the exact protocol: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## How it works

```
image(s) + question ─► MedRAX agent (unchanged, pinned) ─► answer
                                                              │
        ┌─────────────────────────────────────────────────────┘
        ▼
  claims ─► input guard ─► specialists ─► per-claim verdict ─► answer / partial / abstain
  (what is   (frontal CXR?)  4 DenseNet-121 classifiers          VERIFIED · CONTRADICTED ·
  asserted)                  + PSPNet segmenter                  UNCERTAIN · UNVERIFIABLE
```

| Check | How |
|---|---|
| Input guard | Autoencoder reconstruction error (rejects CT) + anatomy plausibility from the segmenter (rejects lateral views). Unchecked images are reported as such. |
| Presence | Four classifiers under test-time augmentation; the mean must clear the operating point by a margin and enough models must agree |
| Heart size | Segmenter's cardiothoracic ratio as a second, different tool |
| Side | Mirror-swap test; the weakest check, so it can only leave a claim unconfirmed, never contradict it |
| Change over time | Score change must exceed a noise band, with the models agreeing on direction; no effusion or heart-size comparison across PA ↔ AP |
| Multiple choice | The chosen option's text becomes claims; yes/no options borrow the finding from the question stem; negated questions are not checked |

Full design, thresholds and trade-offs: [docs/DESIGN.md](docs/DESIGN.md).

### Setups compared

| | What runs | Abstains? |
|---|---|---|
| **A** | MedRAX as published, with an open vision model as backbone (served by Ollama or vLLM; the smoke run used `gemma4:e4b`) instead of GPT-4o | never |
| **B** | A + "check your answer against the tool outputs, reply `ABSTAIN` if you cannot confirm it" | if the LLM says so |
| **C** | A + the mandatory verifier (ensembles `full` / `independent`; policies `lenient` / `mid` / `strict`) | on verifier verdict |
| **B+C** | B's answers, abstain if B or the verifier does | either |

Data: a frozen, case-level, category-stratified subset of [ChestAgentBench](https://huggingface.co/datasets/wanglab/chestagentbench): 1,000 test + 200 tuning questions. Thresholds are chosen on the tuning split only, with a rule fixed in advance. Metrics: accuracy, coverage, accuracy when answering, abstention precision vs random, risk–coverage curve, all with case-clustered bootstrap intervals.

## Results

Every number in this section is generated from a `results.json` by `scripts/results_table.py`. None is typed by hand.

### Stage 1: smoke run (about 40 tuning + 100 test questions)

A pipeline check on a small subset (107 test questions from 26 cases, 44 tuning questions), backbone `gemma4:e4b` via Ollama on a Colab T4. The intervals are wide.

<!-- RESULTS:smoke -->
| Setup | Accuracy | Coverage | Accuracy when answering (95% CI) | Change vs A, accuracy when answering (95% CI, points) |
|---|---|---|---|---|
| A: MedRAX | 36.4% | 100.0% | 36.4% (27.1 to 46.2) | - |
| Always B (prior) | 43.9% | 100.0% | 43.9% (33.7 to 53.3) | n/a |
| B: MedRAX self-verify | 25.2% | 52.3% | 32.1% (21.4 to 44.9) | -13.8 to +5.0 |
| C[full/lenient]: MedRAX + verifier | 36.4% | 96.3% | 36.9% (27.1 to 47.1) | -0.1 to +1.5 |
| C[full/mid]: MedRAX + verifier | 36.4% | 66.4% | 40.8% (27.6 to 54.2) | -1.5 to +10.5 |
| C[full/strict]: MedRAX + verifier | 36.4% | 14.0% | 40.0% (14.3 to 54.5) | -22.0 to +18.4 |
| C[independent/lenient]: MedRAX + verifier | 36.4% | 95.3% | 37.3% (27.2 to 47.8) | -0.0 to +2.4 |
| C[independent/mid]: MedRAX + verifier | 36.4% | 68.2% | 39.7% (26.5 to 53.2) | -2.4 to +9.1 |
| C[independent/strict]: MedRAX + verifier | 36.4% | 15.9% | 35.3% (13.3 to 56.3) | -23.9 to +18.1 |
| B+C[mid] | 25.2% | 33.6% | 38.9% (24.1 to 57.6) | -9.2 to +16.9 |

107 test questions from 26 cases. Verifier verdicts on the answered options (independent ensemble): unverifiable 52%, conflict 5%, verified 16%, uncertain 27%. AURC (lower is better): verifier support score 0.676, random ordering 0.636.
<!-- /RESULTS:smoke -->

<p align="center"><img src="docs/img/smoke-benchmark.png" alt="Benchmark tab of the smoke-run page" width="900"></p>

**Reading of the smoke run** (all from the table above and `results/smoke/results.json`):

- The pipeline ran end to end on real data: no agent errors in 107 + 44 questions.
- **No evidence yet that the verifier helps.** C[independent, mid] answers 68.2% of questions with 39.7% accuracy when answering, against 36.4% for A; the change is -2.4 to +9.1 points (95% CI), which includes zero. The other C variants are the same: intervals include zero.
- **The verifier's ranking is not better than random here.** Area under the risk-coverage curve is 0.676 (independent) and 0.666 (full), against 0.636 for random order; lower is better. Of the 34 answers withheld by C[independent, mid], 70.6% were wrong, against 63.6% expected from random withholding (no interval computed for this difference).
- **Self-verification (B) did not help.** It abstains on 47.7% of questions and is right on 32.1% of those it answers, below A's 36.4%.
- **The backbone is weak.** A (36.4%) is below the always-B answer prior (43.9%), so the model has not beaten a constant guess on this sample. A stronger or different backbone is needed before the comparison is informative.
- **The verifier can touch about half the answers**: 16% verified, 27% uncertain, 5% contradicted, 52% have nothing it can check (outside its 14 findings, or no image passed the frontal-radiograph guard). On the full test split, the audit finds 51% of images pass the guard, 79% of questions have at least one frontal image, and the correct option is checkable for 47% (`results/smoke/audit_test.json`).
- **The tuning step was uninformative.** All 12 grid points gave the same coverage and accuracy on the 44 tuning questions, so the chosen thresholds (margin 0.05, vote fraction 0.5) come from the tie-break rule, not from evidence. On the test answers the same settings do change verdicts, so a flat grid on a small sample is plausible, but this has not been confirmed. `tune.py` now records the verdict counts per grid point and warns when the grid is flat.

Nothing here should be quoted as a finding about MedRAX or the verifier; it shows what the Stage 2 run has to settle.

### Stage 2: full subset (1,000 test + 200 tuning questions)

<!-- RESULTS:full -->
*Not run yet.*
<!-- /RESULTS:full -->

## Status

**Done**

- [x] Verifier: claims, guard, presence / heart size / side / change checks, omission sweep, multiple-choice adapter
- [x] Unit tests, real-image guard tests, and a whole-pipeline test on a fake benchmark with a mock LLM
- [x] Benchmark pipeline: stratified subset, image preparation, runs A and B through MedRAX, verification C, tuning, analysis
- [x] Colab notebook (T4): self-tests, data audit, backbone server, Stage 1 smoke and Stage 2 full cells; resumable
- [x] Demo page (standalone HTML), including a results tab and an "on your own X-rays" mode
- [x] Live app (`app.py`) with the same look and the same model connection
- [x] Stage 1 smoke run (107 test questions, `gemma4:e4b`), results committed in `results/smoke/`

**Next**

- [ ] Find out why the tuning grid was flat on the 44 tuning questions (rerun `tune` with the new verdict counts; larger tuning split in Stage 2)
- [ ] Try a stronger or different backbone (the smoke run's A is below the answer prior), then Stage 2: the full 1,000 + 200 subset
- [ ] Longitudinal evaluation on [MI-CXR](https://github.com/AIDASLab/MI-CXR) (multi-visit sequences), using the per-interval mode in `mverify/audit.py`
- [ ] Audit of overlap between the specialists' training data and the benchmark
- [ ] Re-calibrate the input guard on more than 16 images

## Quick start

**Verifier and demo (CPU, works on an 8 GB laptop)**

```bash
git clone https://github.com/<your-user>/cxr-second-reader && cd cxr-second-reader
pip install -r requirements.txt
python -m pytest -q tests/test_logic.py tests/test_mc.py tests/test_loader.py   # fast, no weights
python -m pytest -q tests/test_guard.py        # real images; downloads ~370 MB of weights once
python -m mverify.demo.export --vlm scripted   # bundled samples -> results/demo_data.json
python -m mverify.demo.build --demo results/demo_data.json --out demo/index.html
```

Open `demo/index.html` in a browser.

**Benchmark (GPU, free Colab T4)**: open `colab/medrax_verified.ipynb` in Colab, put this repo as `medrax-verified.zip` in `MyDrive/medrax_verified/`, and run the sections in order. Stage 1 gives a demo page from a small subset in a short run; Stage 2 repeats it on the full subset and reuses the Stage 1 answers. Section 9 zips the files to commit here.

**Pipeline test without any model:** `bash scripts/setup_medrax.sh MedRAX && bash tests/e2e/run_e2e.sh MedRAX`.

### The demo page on your own X-rays

```bash
# any OpenAI-compatible server with a vision model (Ollama, vLLM, LM Studio)
python -m mverify.demo.export --images my_xrays/ --vlm openai --model qwen2.5vl:7b \
    --base-url http://localhost:11434/v1 --out results/mine.json
# or reports you already have from any VLM: {"file.png": "report text", ...}
python -m mverify.demo.export --images my_xrays/ --vlm reports --reports my_reports.json --out results/mine.json
python -m mverify.demo.build --demo results/mine.json --out demo/mine.html
```

Every `.png` / `.jpg` becomes one case. Images that fail the frontal-radiograph check are listed as "Not checked". Priors, titles, views and an "Over time" series can be set in a `cases.json` next to the images (see `mverify/demo/export.py`).

### Live app

```bash
python app.py                                  # http://127.0.0.1:7860
OPENAI_BASE_URL=http://localhost:11434/v1 MEDRAX_VLM_MODEL=qwen2.5vl:7b python app.py
```

It shows the VLM read that the verifier checks, not a MedRAX agent run; the agent runs in the benchmark.

## Repository layout

```
mverify/            verifier: claims, findings, specialists, verify, guard, mc (multiple choice), audit, vlm
mverify/bench/      subset, smoke_split, prepare_images, selftest, run (A/B), verify_runs (C), tune, analyze, audit_data, decide
mverify/demo/       export (cases → JSON), build + template.html (standalone page), static (server-side render)
app.py              live app
colab/              medrax_verified.ipynb (generated by scripts/make_notebook.py)
scripts/            setup_medrax.sh, make_notebook.py, results_table.py, check_backend.py
docs/               DESIGN.md, EXPERIMENTS.md, img/
results/            demo_data.json (scripted demo); smoke/ = Stage 1 outputs (page, results, policy, audit); full/ after Stage 2
data/samples/       9 public chest X-rays; data/scripted_reports.json (Claude-written reads, labelled)
tests/              unit, guard (real images), e2e (mock LLM + fake benchmark)
```

## Limits

- The specialists can be wrong. In the bundled demo they "verify" *no pneumothorax* on a day-6 post-intubation film from a case labelled pneumothorax (it may have resolved by then; the source does not say). A verified claim means the models agree, not that it is true.
- Only 14 findings can be checked. Devices, diagnoses and many ChestAgentBench options are UNVERIFIABLE and pass through unchanged, except under the strict policy. `audit_data` measures that share before any GPU time is spent.
- Classifier scores are operating-point-normalised, not calibrated probabilities.
- An open backbone that fits a T4 will not match the paper's GPT-4o numbers. Only A vs B vs C on the same backbone is comparable.
- The two deviations from the published MedRAX run (re-encoded backbone image; unreadable benchmark files replaced by a first-frame PNG) are applied to every setup alike; see [DESIGN.md §7](docs/DESIGN.md).

## References

- A. Fallahpour, J. Ma, A. Munim, H. Lyu, B. Wang. **MedRAX: Medical Reasoning Agent for Chest X-ray.** ICML 2025, PMLR 267:15661–15676. [proceedings](https://proceedings.mlr.press/v267/fallahpour25a.html) · [arXiv:2502.02673](https://arxiv.org/abs/2502.02673) · [code](https://github.com/bowang-lab/MedRAX). Source of the agent and of ChestAgentBench.
- J. P. Cohen et al. **TorchXRayVision: A library of chest X-ray datasets and models.** MIDL 2022, PMLR 172:231–249. [proceedings](https://proceedings.mlr.press/v172/cohen22a.html) · [arXiv:2111.00595](https://arxiv.org/abs/2111.00595) · [code](https://github.com/mlmed/torchxrayvision). Source of the specialist models.
- S. S. Cho, Y. Han, J. Do. **MI-CXR: A Benchmark for Longitudinal Reasoning over Multi-Interval Chest X-rays.** Findings of ACL 2026. [arXiv:2605.15574](https://arxiv.org/abs/2605.15574) · [code](https://github.com/AIDASLab/MI-CXR). Motivates the longitudinal mode (verify each interval, then build the trajectory); not yet evaluated here.

## Licence and data

- **Code**: Apache-2.0 (see `LICENSE`). MedRAX (Apache-2.0) and TorchXRayVision (Apache-2.0) are installed, not vendored; see `NOTICE`.
- **ChestAgentBench** questions and figures are built from Eurorad cases (European Society of Radiology) under **CC BY-NC-SA 4.0**. The dataset is not in this repo. Result pages built with `--bench-examples` (the notebook does this) show benchmark questions and figures; those pages, and any `results/` folder containing them, are **non-commercial, attribution required, share-alike**.
- **Sample images** in `data/samples/`: NIH ChestX-ray14 and TorchXRayVision test images, and covid-chestxray-dataset cases from Radiopaedia (CC BY-NC-SA, credited on the page). Non-commercial use.
- `data/scripted_reports.json` is text written by Claude and labelled as such. It is not an expert reading.
- The guard's negative test images are journal figures and are not redistributed; see `tests/README.md`.
