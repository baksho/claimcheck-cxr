# Design

How the verifier works, why it is built this way, and where it stops being trustworthy.
For the experiments see [EXPERIMENTS.md](EXPERIMENTS.md).

## 1. Problem

A chest X-ray agent (MedRAX) lets an LLM choose imaging tools in a reasoning loop and then
answer. The MedRAX paper lists three limitations that matter here: conflicting tool outputs
are not resolved, there is no uncertainty estimate, and the agent never refuses to answer.

Two properties of that design make a second check worth having:

* The LLM decides **whether** to call a tool. It can skip the tool that would have caught its
  mistake.
* The tools are used to *help produce* an answer, not to *audit* it. Nothing compares the
  final answer with the tool outputs.

**Idea.** Keep the agent unchanged. After it answers, run a fixed, deterministic checker that
turns the answer into claims and tests every claim on every image with specialist models that
are separate from the agent. Withhold what is contradicted or cannot be confirmed.

## 2. Architecture

```
                     ┌───────────────────────── unchanged MedRAX agent (pinned commit) ─────────────────────────┐
 image(s) + question │  LangGraph ReAct loop; LLM picks tools (classifier, segmenter, VQA, grounding, report ...) │ answer
 ───────────────────►│                                                                                           ├────────┐
                     └───────────────────────────────────────────────────────────────────────────────────────────┘        │
                                                                                                                           ▼
   ┌──────────────────────────── mandatory verifier (fixed code, no LLM, runs on every answer) ──────────────────────────────────┐
   │                                                                                                                            │
   │  answer ─► claims ─► input guard ─► specialists ─► per-claim verdict ─► per-option/report verdict ─► answer / partial / abstain │
   │            (what is   (is this a    (4 DenseNets    VERIFIED / CONTRADICTED /          + support score                         │
   │            asserted)  frontal CXR?)  + PSPNet)       UNCERTAIN / UNVERIFIABLE                                                  │
   └────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

| Module | Role |
|---|---|
| `mverify/claims.py`, `findings.py` | Free text → atomic claims: finding, present/absent, side, change over time. Finding vocabulary maps VLM wording onto the 14 labels the specialists know. Anything else (devices, diagnoses, COVID-19) is marked UNVERIFIABLE and never passes as verified. |
| `mverify/specialists.py` | The specialist models and their raw outputs (below). Runs on GPU when available (`MVERIFY_DEVICE` overrides). Reads images with Pillow (first frame; 8/16-bit, float, palette, CMYK; DICOM via TorchXRayVision). |
| `mverify/guard.py` | Input guard: refuse to judge anything that is not a frontal chest radiograph. |
| `mverify/verify.py` | Claim → verdict: presence, heart size, side, change. `Policy` holds all thresholds. Report-level decision: ANSWER / PARTIAL / ABSTAIN. |
| `mverify/mc.py` | Multiple-choice adapter used by the benchmark: option text → claims → one verdict and a support score per option. |
| `mverify/audit.py` | The agent wrapper for free-text reports, including the longitudinal mode (verify each interval, build the trajectory only from certified intervals). |
| `mverify/vlm.py` | VLM backends for the demo and the live app (OpenAI-compatible server, Ollama, pasted report, scripted). |
| `mverify/bench/` | Benchmark pipeline: subset, image preparation, runs A/B, verification C, tuning, analysis. |
| `mverify/demo/` | Standalone HTML page (`export` → JSON, `build` + `template.html` → page) and the server-side renderer used by `app.py`. |

## 3. The specialists

All from [TorchXRayVision](https://github.com/mlmed/torchxrayvision), a library that is
explicitly "not for medical use". They are research models, so the verifier treats their
agreement as evidence, not as ground truth.

| Component | What it is | Used for |
|---|---|---|
| Classifier ensemble | Four DenseNet-121 models trained on different data (`all`, `chex`, `mimic_ch`, `nih`) | Presence of 14 findings |
| Segmenter | PSPNet (ChestX-Det): left lung, right lung, heart | Cardiothoracic ratio; guard; side test |
| Autoencoder | ResNetAE ("101-elastic") | Guard: reconstruction error separates radiographs from CT |

**Independence.** MedRAX's own classifier tool is the `all` DenseNet. If the verifier used the
same model it would partly re-ask the agent's own tool. The **independent** ensemble drops it
(three DenseNets the agent never sees); the **full** ensemble keeps all four. Both are
reported.

**Test-time augmentation.** Each classifier scores the original plus ±4° rotations and a 4%
zoom (no flips, which would swap sides). The spread across views is a stability signal.

## 4. How a claim becomes a verdict

1. **Guard.** Two independent signals must both pass: low autoencoder reconstruction error
   (rejects CT and non-radiographs), and anatomy plausibility from the segmenter (two lungs of
   plausible size, patient-left lung on the image right, a segmented heart; rejects lateral
   views). Thresholds were set on 9 frontal CXRs vs 4 CT slices and 3 lateral views, so they are
   sanity thresholds, not calibrated ones. The benchmark reports the guard's pass rate.
2. **Presence.** *Present* needs the ensemble mean to exceed the operating point 0.5 by
   `margin` **and** at least `min_vote_frac` of the models on the same side. *Absent* is the
   mirror image. Anything else is *uncertain*. High spread under TTA (`max_tta_std`) also
   forces *uncertain*.
3. **Heart size.** For cardiomegaly the segmenter's cardiothoracic ratio is a second, different
   tool. If it contradicts the classifier, the claim becomes uncertain.
4. **Side.** A mirror-swap test: replace one lung's region with the mirrored other side and see
   whether the finding's score drops. This is the weakest check, so a side mismatch makes the
   claim *unconfirmed*, never *contradicted*.
5. **Change over time.** The score change between prior and current must exceed a noise band
   (`min_delta`), with the models agreeing on its direction. Effusion, heart size and
   enlarged cardiomediastinum are not compared across a PA ↔ AP change, because projection
   alone shifts them.
6. **Omission sweep** (free-text mode). Findings the VLM did not mention but the specialists
   score above `omission_score` are flagged. A missed critical finding (pneumothorax,
   pneumomediastinum, enlarged cardiomediastinum) triggers abstention.

Default `Policy` values: margin 0.10, vote fraction 0.75, TTA std 0.08, CTR 0.48 / 0.55, side
drop 0.10, min delta 0.08, omission score 0.70. In the benchmark, `margin` and the vote
fraction are tuned on the tuning split (see EXPERIMENTS.md).

### Verdicts

| Verdict | Meaning |
|---|---|
| VERIFIED | Specialists confirm the claim |
| CONFLICT / CONTRADICTED | Specialists confidently say the opposite |
| UNCERTAIN | Checkable, but specialists split, sit near the threshold, or are unstable |
| UNVERIFIABLE | Nothing checkable: no frontal CXR, finding outside the vocabulary, negated question |

Each also carries a continuous **support score** (the weakest claim's signed margin from the
operating point, averaged over images), used for risk–coverage curves.

### Report-level decision (free text)

* **ANSWER**: every claim verified.
* **PARTIAL**: verified claims are kept; the rest are withheld.
* **ABSTAIN**: any VLM-vs-specialist conflict, or a critical finding that cannot be confirmed
  either way. The agent says so and refers to a radiologist.

## 5. Multiple-choice adapter (benchmark)

ChestAgentBench asks six-option multiple-choice questions. `mverify/mc.py`:

* The chosen option's text becomes claims. Yes/no and side-only options borrow the finding
  from the question stem ("Is there a pleural effusion?" + "Yes, on the right").
* "Normal study" means none of the six common acute findings is present.
* **Negated questions** (NOT / EXCEPT) are not checked: UNVERIFIABLE.
* With several images, an option is VERIFIED only if every frontal image agrees; images that
  fail the guard are ignored.
* Every option A–F is verified once per question, so a run can be re-analysed under any
  policy without re-running the specialists.

### Abstention policies (setup C)

| Policy | Abstain when the chosen option is | Reading |
|---|---|---|
| `lenient` | CONFLICT | only when the specialists contradict |
| `mid` | CONFLICT or UNCERTAIN | also when they cannot decide |
| `strict` | CONFLICT, UNCERTAIN or UNVERIFIABLE | answer only what the specialists confirmed |

UNVERIFIABLE passes through under `lenient` and `mid`. Many options are outside the
vocabulary, so the share of questions the verifier can touch at all is the first thing to
measure (`mverify.bench.audit_data`).

## 6. Why fixed code instead of an LLM that calls tools

| | MedRAX | This verifier |
|---|---|---|
| Who decides to check | the LLM | always runs |
| Cost | tool calls vary per question | a fixed specialist pass per image, cached |
| Failure mode | the LLM skips the tool that would have caught the error | the specialist is wrong, or the claim is outside its vocabulary |
| Reproducibility | depends on the LLM's tool choices | deterministic given the answer |

The trade-off is flexibility: the verifier can only check what its vocabulary and specialists
cover. The benchmark compares the two directly: setup B asks the agent to check itself
(LLM-decided), setup C checks mandatorily.

## 7. Backbone and deviations from published MedRAX

The agent, tools, system prompt, task wording and answer parsing are MedRAX's, from the pinned
commit (`MEDRAX_COMMIT`). Differences, identical for every setup:

1. **Open backbone.** An open vision model served by Ollama or vLLM instead of GPT-4o, so the whole study
   runs on a free Colab T4 (the notebook tries a list of candidates and uses the first that handles images and tool
   calls; the smoke run used `gemma4:e4b`). Absolute accuracy will not match the paper.
2. **Re-encoded image for the backbone.** First frame, RGB, longest side ≤ 1024 px, PNG.
   MedRAX's encoder sends raw files that model servers may reject (multi-frame GIF/TIFF,
   16-bit PNG) and that can fill the context. The tools read the files themselves.
3. **`prepare_images`.** Files that MedRAX's tools cannot read with current imageio (multi-frame,
   16-bit, float, CMYK) are replaced by a first-frame 8-bit PNG copy for all setups, listed in
   `prepared_images.json`. Older imageio returned the first frame by itself; this restores what
   the tools saw.
4. **Context.** Ollama is started with `OLLAMA_CONTEXT_LENGTH=16384`; the default 4096 silently
   truncates MedRAX's long prompt.

## 8. Limits

* A VERIFIED claim means the specialist models agree, not that the claim is true. In the
  bundled demo, the specialists "verify" *no pneumothorax* on a day-6 post-intubation film from a
  case labelled pneumothorax (it may have resolved by then; the source does not say).
* The verifier checks whether a finding is present on the image, not whether an option answers the question asked. A distractor that is true of the image can be VERIFIED too. The option audit (docs/EXPERIMENTS.md, Q7) measures how much this matters; on the smoke sample the verdicts did not separate the correct option from the wrong ones, but the sample is small.
* Only the 14 labels can be checked. Devices, diagnoses and most free-form options are
  UNVERIFIABLE.
* Classifier scores are operating-point-normalised, not calibrated probabilities. The
  0.5 ± margin band is a decision rule, not a confidence interval.
* The guard's thresholds come from 16 images.
* The specialists are trained on public datasets that may overlap in distribution with the
  benchmark; this was not audited.
* Research prototype. Not for clinical use.
