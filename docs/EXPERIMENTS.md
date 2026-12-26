# Experiments

Protocol, setups, metrics and how to reproduce. Design rationale is in [DESIGN.md](DESIGN.md).
Numbers live in `results/<stage>/results.json` and are copied into the README by
`scripts/results_table.py`; nothing in the prose here is a measured result.

## Questions

| | Question |
|---|---|
| Q1 | Does a mandatory verifier raise **accuracy when answering** at an acceptable **coverage**, compared with the plain agent (A)? |
| Q2 | Is mandatory checking better than asking the agent to check itself and abstain (B)? |
| Q3 | Is **abstention** informative? Are the withheld answers wrong more often than random withholding at the same coverage? |
| Q4 | Does it matter that the verifier shares a classifier with the agent's own tool (`full` vs `independent` ensemble)? |
| Q5 | How much of the benchmark can the verifier touch at all (share of options with a checkable claim on a frontal CXR)? |
| Q6 | Which question categories benefit, and which are untouched? |
| Q7 | Independently of the backbone: do the verifier's verdicts on the six options separate the correct option from the wrong ones? (**option audit**) |

## Setups

| | What runs | Abstains? |
|---|---|---|
| **A** | MedRAX as published (agent, tools, prompt, answer parsing from the pinned commit), open vision model via Ollama or vLLM (smoke run: `gemma4:e4b`) | never |
| **B** | A + one instruction: check the chosen option against the tool outputs and answer `ABSTAIN` if it cannot be confirmed. A forced letter is collected as well | if the LLM says so |
| **C** | A's answers, then the mandatory verifier, no extra LLM calls. Ensembles `full` (4 DenseNets) and `independent` (3, without the agent tool's own model). Policies `lenient`, `mid`, `strict` | on verifier verdict |
| **B+C** | B's answers; abstain if B or the verifier does | either |

Reference baseline: **always-B**, because ChestAgentBench answers are skewed towards option B.

All setups use the same questions, backbone, images and image preparation. Only the abstention
logic differs.

## Data

[ChestAgentBench](https://huggingface.co/datasets/wanglab/chestagentbench) (2,500
multiple-choice questions on 675 Eurorad cases, 7 categories; CC BY-NC-SA 4.0).

* **Subset.** `mverify.bench.subset` freezes a case-level, category-stratified subset:
  **1,000 test + 200 tuning questions**, seed 42. Whole cases go to one split only (questions on
  one case share images, so splitting a case would leak). Strata are each case's primary
  category; each stratum gets a question budget proportional to its share of the full
  benchmark. Tuning cases are drawn first, then test.
* **Smoke subset.** `mverify.bench.smoke_split` takes **40 tune + 100 test** questions, all
  inside the frozen split (seed 7), for a quick end-to-end run. It is a pipeline check, not an
  estimate: its confidence intervals are wide.
* **Image preparation.** `mverify.bench.prepare_images` replaces files MedRAX's tools cannot
  read with current imageio by a first-frame 8-bit PNG copy, for all setups alike. The list is in
  `prepared_images.json`.
* **Data audit** (`mverify.bench.audit_data`, run before any LLM time is spent): image formats,
  size statistics, images per question, guard pass rate, and the share of options that are
  checkable. This answers Q5 independently of any model.

## Protocol

1. `subset` → `prepare_images` → `audit_data`.
2. **Tune on the tuning split only.** `mverify.bench.tune` runs A on the tuning questions and
   searches `margin ∈ {0.05, 0.10, 0.15, 0.20}` × `min_vote_frac ∈ {0.5, 0.75, 1.0}` under a
   pre-registered rule: **maximise accuracy-when-answering of C[mid] subject to coverage ≥ 0.70**;
   ties go to higher coverage. The chosen `Policy` is written to `policy.json` and frozen.
3. Run A and B on the test split (`mverify.bench.run`; resumable, JSONL per question).
4. Run the verifier over the test answers (`mverify.bench.verify_runs`), once per ensemble;
   every option A–F is verified once, so any policy can be applied afterwards.
5. `mverify.bench.analyze` computes all metrics; `python -m mverify.bench.option_audit` computes Q7 from the same verifier output; `mverify.demo.export --bench-examples` +
   `build` produce the results page; `scripts/make_report.py <stage>` writes `results/<stage>/REPORT.md` from the saved files.

No threshold, policy, prompt or filter is changed after the test split has been run.

## Metrics

| Metric | Definition |
|---|---|
| Accuracy | correct forced answers / all questions (an unparsed answer counts as wrong) |
| Coverage | answered / all |
| Accuracy when answering | correct among answered ("selective accuracy") |
| Abstention precision | share of withheld questions whose forced answer was wrong. Compared with random withholding at the same coverage, whose expected precision equals the setup's overall error rate |
| Risk–coverage curve, AURC | built from the verifier's support score (lower AURC is better), against the same curve with random order |
| Per category | all of the above split by ChestAgentBench category |
| Option audit (Q7) | over all options of all test questions: P(option correct \| verdict) with the 1-in-6 base rate as reference; verified minus conflict in points; AUROC of the support score for correct vs wrong option (ties count one half); the "verifier-only pick" (the only VERIFIED option) and how often it is right; verdict shares of the gold option; share of questions with two or more VERIFIED options. Case-clustered bootstrap, as above. Needs no agent answers, so it does not depend on the backbone |
| Uncertainty | 95% intervals from a **case-clustered bootstrap** (1,000 resamples of whole cases, seed 0); differences against A use a paired bootstrap |

A high accuracy-when-answering is easy to buy with low coverage, so the two are always shown
together, and Q3 asks whether the *choice* of what to withhold beats chance.

## Stages

| Stage | What | Where it runs | Status |
|---|---|---|---|
| 0 | Unit tests; pipeline test on a fake benchmark with a mock LLM | CPU | done |
| 1 | **Smoke**: about 40 tune + 100 test (realised: 44 tune, 107 test, 26 cases), setups A, B, C | Colab T4 | done; results in `results/smoke/`, table in the README |
| 2 | **Full**: 1,000 test + 200 tune, reusing Stage 1 answers. Run the option audit first (Q7): it needs only the verifier, and shows whether Q1 to Q3 can be informative with any backbone | Colab T4 | planned (`RUN_FULL` in the notebook) |
| 3 | Other backbones (A was below the answer prior in Stage 1) | Colab T4 | planned |
| 4 | Longitudinal evaluation on MI-CXR (multi-visit sequences) | — | planned |

## Reproduce

Everything runs from `colab/medrax_verified.ipynb` (generated by `scripts/make_notebook.py`)
on a free T4. Outputs are written to Drive and the notebook resumes after a disconnect.

```
Section 1  code and MedRAX install (pinned commit, Python 3.13 compatible)
Section 2  ChestAgentBench download, image preparation, frozen split
Section 3  GPU self-tests (specialists on GPU vs CPU; MedRAX tools on a benchmark image)
Section 4  data audit
Section 5  backbone server (Ollama, OLLAMA_CONTEXT_LENGTH=16384; vLLM alternative)
Section 7  Stage 1: smoke
Section 8  Stage 2: full
Section 9  zip of shareable outputs for this repo
```

Putting results into the repo:

```bash
unzip for_repo/<model>.zip -d tmp/
cp -r tmp/smoke/*  results/smoke/        # index.html, results.json, questions.json, policy.json, demo_data.json, audit files
python scripts/results_table.py results/smoke/results.json --stage smoke   # rewrites the README block
# later:  ... results/full/ ... --stage full
```

`results_table.py` writes only what is in `results.json`.

The page (`mverify/demo/build.py`) is rebuilt from these files by `.github/workflows/pages.yml` after each push, so committing a stage is all that is needed to update it. How the page decides each verdict (fixed rules in `mverify/bench/insights.py`): Q1, Q3 and Q7 are "helps" or "hurts" only when the 95% case-clustered interval excludes the no-effect value (0 for differences, 0.5 for AUROC); Q2 compares the two setups' interval of change; Q4 to Q6 are descriptive. The headline sentence is derived from Q1, Q3 and Q7 only.

Without a GPU, the verifier and the demo page run on CPU (see the README); only setups A and B
need the backbone.

## Smoke-run notes

- The smoke subset is drawn in whole cases, so the realised sizes differ from the requested 40 + 100.
- The tuning grid was flat on the 44 tuning questions (all 12 points identical), so the policy was chosen by the tie-break. `tune` now stores verdict counts per grid point and warns when the grid is flat; Stage 2 re-tunes on all tuning questions.
- The verifier's support score ranked answers no better than random on the smoke sample (AURC 0.676 vs 0.636, lower is better).
- Option audit (Q7, independent ensemble, 639 options from 107 questions): P(correct) is 17.9% for VERIFIED, 22.9% for CONFLICT, base rate 16.7%; AUROC 0.517 (0.418 to 0.604). No detectable separation, and the interval is wide. Untested hypothesis: the verifier checks whether a finding is present, not whether an option answers the question, so true-but-wrong distractors are verified as well (29% of questions have two or more VERIFIED options). Stage 2 should test this by question type.

## What would change the conclusion

* If most options are UNVERIFIABLE (Q5), coverage barely moves and the verifier touches only a
  slice of the benchmark. The per-category table then matters more than the headline.
* If abstention precision is not above random (Q3), the verdicts are not informative, whatever
  the accuracy-when-answering looks like.
* If `independent` is clearly worse than `full` (Q4), part of the gain comes from re-using the
  agent's own classifier.
* An open backbone that fits a T4 will score well below GPT-4o. Only A vs B vs C on the same backbone is
  comparable; do not compare absolute accuracy with the MedRAX paper.
