import json
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# MedRAX, verified: benchmark run on Colab

Runs the three setups on a frozen ChestAgentBench subset (1,000 test + 200 tuning questions, whole cases, stratified by category):

* **A**: MedRAX as published (pinned commit), with an open vision model as the backbone instead of GPT-4o
* **B**: the same agent, told to check its answer against the tools and say ABSTAIN when it can't confirm it
* **C**: A's answers checked by the mandatory specialist verifier (no extra LLM calls)

It runs in two stages. **Stage 1** (section 7) runs A, B and C on a small smoke subset and builds the demo page from real numbers. **Stage 2** (section 8) repeats this on the full subset and rebuilds the page. Everything is written to Google Drive and every step **resumes** where it stopped, so a disconnect costs minutes, not the run. Use a GPU runtime (Runtime → Change runtime type → T4 GPU).

What to expect: an open 7B model will score well below the paper's GPT-4o numbers. The question is whether C improves on A at equal coverage, and whether it beats B.
""")
code("""
from google.colab import drive
drive.mount('/content/drive')
DRIVE_DIR = '/content/drive/MyDrive/medrax_verified'   # results go here (and claimcheck-cxr.zip, only if REPO_URL is empty). Spaces are fine.
import os, shutil, subprocess, json
os.makedirs(DRIVE_DIR, exist_ok=True)
# Shell commands split paths at spaces ("Colab Notebooks"), so they use a space-free link to the Drive folder.
WORK = '/content/work'
if os.path.islink(WORK): os.unlink(WORK)
os.symlink(DRIVE_DIR, WORK); os.chdir('/content')

def sh(cmd):
    # Run a shell command, stream its output here, and stop the cell if it fails.
    print('$', cmd if len(cmd) < 200 else cmd[:200] + ' ...', flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end='', flush=True)
    if p.wait() != 0:
        raise RuntimeError(f'command failed (exit {p.returncode}); see the output above. Finished work is kept.')

free = shutil.disk_usage(WORK).free / 1e9
print(f'Drive folder: {DRIVE_DIR}  (free on Drive: {free:.2f} GB)')
if free < 0.3:
    print('WARNING: little Drive space left. Results need roughly 0.1-0.3 GB; the dataset stays on the Colab disk.')
sh('nvidia-smi --query-gpu=name,memory.total --format=csv')
""")
md("""
## 1. Code
The code is cloned from `REPO_URL` (the GitHub repo). If the repo is not up to date yet, set `REPO_URL` to an empty string and put `claimcheck-cxr.zip` in the Drive folder set as `DRIVE_DIR` above. MedRAX is cloned at the pinned commit and its imports are checked at the end of the install. All heavy work runs in subprocesses, so no runtime restart is needed.
""")
code("""
REPO_URL = 'https://github.com/baksho/claimcheck-cxr.git'   # set to '' to use claimcheck-cxr.zip from the Drive folder instead
CODE = '/content/claimcheck-cxr'
if REPO_URL:
    sh(f'rm -rf {CODE} && git clone -q {REPO_URL} {CODE}')
else:
    assert os.path.exists(f'{WORK}/claimcheck-cxr.zip'), f'claimcheck-cxr.zip not found in {DRIVE_DIR}'
    sh(f'rm -rf {CODE} && unzip -q -o {WORK}/claimcheck-cxr.zip -d /content/')
assert os.path.exists(f'{CODE}/mverify/bench/option_audit.py'), 'this copy of the code is older than the notebook: push the latest commit or use the zip'
os.chdir(CODE)
sh('bash scripts/setup_medrax.sh /content/MedRAX')     # ends with "imports OK: ..." or stops with the error
sh('python -m pytest -q tests/test_logic.py tests/test_mc.py')
""")
md("""
## 2. ChestAgentBench
About 0.8 GB of figures, so it goes on the Colab disk, not on Drive; it is downloaded again in each new session (a minute or two). Only the small split files are kept on Drive. A few benchmark images are multi-frame or 16-bit files that MedRAX's own tools cannot read with current libraries; the prepare step gives every setup the same first-frame 8-bit copy of those and lists them in `results/prepared_images.json`. The questions and images come from Eurorad cases (CC BY-NC-SA 4.0): fine on a non-commercial page with attribution, which the demo adds.
""")
code("""
DATA = '/content/chestagentbench'
if not os.path.exists(f'{DATA}/metadata.jsonl'):
    from huggingface_hub import snapshot_download
    for rid in ['wanglab/chestagentbench', 'wanglab/chest-agent-bench']:   # the id has appeared under two spellings
        try:
            snapshot_download(rid, repo_type='dataset', local_dir=DATA)
        except Exception as e:
            print(rid, '->', type(e).__name__, e); continue
        if os.path.exists(f'{DATA}/metadata.jsonl'):
            print('downloaded', rid); break
if not os.path.isdir(f'{DATA}/figures'):
    sh(f'unzip -q {DATA}/figures.zip -d {DATA}')
assert os.path.exists(f'{DATA}/metadata.jsonl') and os.path.isdir(f'{DATA}/figures'), 'download incomplete: see the messages above'
# Multi-frame, 16-bit, float and CMYK images break MedRAX's own tools; give A, B and C the same first-frame 8-bit copy.
sh(f'python -m mverify.bench.prepare_images --data-dir {DATA} --manifest {WORK}/results/prepared_images.json')
sh(f'wc -l {DATA}/metadata.jsonl')
""")
code("""
SPLIT = f'{WORK}/splits/cab_subset.json'
os.makedirs(f'{WORK}/splits', exist_ok=True)
if not os.path.exists(SPLIT):      # frozen once; never regenerate after results exist
    sh(f'python -m mverify.bench.subset --data-dir {DATA} --out {SPLIT} --test 1000 --tune 200 --seed 42')
s = json.load(open(SPLIT)); print({k: s[k]['n_questions'] for k in ('tune', 'test')}, s['test']['by_category'])
""")
md("""
## 3. GPU self-tests (about 2-4 minutes)
Before anything long: the verifier's models must run on the GPU and give the same scores as on CPU, and MedRAX's three tools must load and run on a benchmark image (this also downloads their weights). Either check stops the notebook with the reason if it fails.
""")
code("""
sh(f'python -m mverify.bench.selftest specialists --data-dir {DATA} --split-file {SPLIT} --n 4')
sh(f'python -m mverify.bench.selftest medrax-tools --medrax-dir /content/MedRAX --data-dir {DATA} --split-file {SPLIT} --device cuda')
""")
md("""
## 4. Data audit (GPU, roughly 5-15 minutes)
How many images pass the frontal-radiograph guard and how often the correct option is something the verifier can check at all. If this number is tiny, C can only help on a small slice; we report that either way. The progress bar shows images done.
""")
code("""
sh(f'python -m mverify.bench.audit_data --data-dir {DATA} --split-file {SPLIT} --split test --out {WORK}/results/audit_test.json')
""")
md("""
## 5. Backbone server
Default: Ollama. MedRAX needs a model that takes images **and** emits OpenAI-style tool calls; `check_backend.py` tests both. Put several candidates in `MODELS`; the first that passes is used. If none pass, use the vLLM cell below instead.

The context window is set to 16,384 tokens: on a GPU under 24 GB Ollama otherwise defaults to 4,096 and silently cuts longer prompts, and MedRAX conversations (images, tool descriptions, tool outputs) are longer than that.
""")
code("""
MODELS = ['gemma4:e4b', 'mimo-v2.6:9b']      # the Stage 1 results in this repo used the first one that passed
# MODELS = ['qwen2.5vl:7b', 'qwen2.5vl:3b']  # the original plan; edit freely, tags must exist in the Ollama library
CTX = 16384
import time, urllib.request
if not shutil.which('ollama'):
    sh('sudo apt-get update -qq && sudo apt-get install -y -qq zstd')   # the Ollama installer needs zstd
    sh('curl -fsSL --retry 3 --retry-delay 5 https://ollama.com/install.sh | sh')
subprocess.Popen(f'OLLAMA_CONTEXT_LENGTH={CTX} OLLAMA_NUM_PARALLEL=2 OLLAMA_KEEP_ALIVE=-1 ollama serve > /content/ollama.log 2>&1', shell=True)
for _ in range(60):                       # wait until the server answers
    try:
        urllib.request.urlopen('http://localhost:11434/api/tags', timeout=2); break
    except Exception:
        time.sleep(1)
else:
    raise RuntimeError('ollama did not start; see /content/ollama.log')
for m in MODELS:
    sh(f'ollama pull {m} 2>&1 | tail -1')
BASE_URL = 'http://localhost:11434/v1'
r = subprocess.run(f'python scripts/check_backend.py --base-url {BASE_URL} --models {",".join(MODELS)}',
                   shell=True, capture_output=True, text=True)
print(r.stdout, r.stderr[-2000:])
last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ''
MODEL = last.split(':', 1)[1].split(',')[0].strip() if last.startswith('PASS') else None
print('Using', MODEL)
sh('ollama ps')   # CONTEXT should be 16384 and PROCESSOR 100% GPU; a CPU share means the model did not fit and runs slowly
""")
md("""
### Alternative: vLLM (only if no Ollama model passed)
Runs in its own environment so it does not fight MedRAX's pinned packages. On a T4 use fp16 (no bf16) and an AWQ build of the 7B model; whether a given checkpoint fits and its tool-call parser works on your runtime is not guaranteed, which is what the check is for.
""")
code("""
USE_VLLM = False
if USE_VLLM:
    sh('sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv')
    sh('pip install -q uv && uv venv --clear -q /content/vllm-env')
    # ensurepip is missing in Colab's venvs; bootstrap pip with get-pip instead
    sh('curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py && /content/vllm-env/bin/python /tmp/get-pip.py -q')
    sh('uv pip install -q --python /content/vllm-env/bin/python vllm')
    VLLM_MODEL = 'Qwen/Qwen2.5-VL-7B-Instruct-AWQ'
    subprocess.Popen(f'/content/vllm-env/bin/vllm serve {VLLM_MODEL} --dtype half --max-model-len 16384 '
                     f'--gpu-memory-utilization 0.75 --enable-auto-tool-choice --tool-call-parser hermes '
                     f'--port 8000 > /content/vllm.log 2>&1', shell=True)
    time.sleep(240)
    BASE_URL, MODEL = 'http://localhost:8000/v1', VLLM_MODEL
    sh(f'python scripts/check_backend.py --base-url {BASE_URL} --models {MODEL}')
""")
md("""
## 6. Pipeline helper
One function runs the whole A → B → C → demo chain on a split. Stage 1 and Stage 2 call it with different splits and output folders. Every step resumes: after a disconnect, rerun the first cell, sections 1, 2, 5 and 6 (the self-tests and the audit can be skipped), then the stage cell again.
""")
code("""
assert MODEL, 'no backbone passed the check'
TAG = MODEL.replace('/', '_').replace(':', '_')
COMMON = f'--medrax-dir /content/MedRAX --data-dir {DATA} --model {MODEL} --base-url {BASE_URL} --workers 2'
import pandas as pd

def run_stats(path):
    df = pd.read_json(path, lines=True)
    print(f"  {os.path.basename(path)}: n={len(df)}  errors={df.error.notna().mean():.2f}  no letter={(df.pred_forced=='').mean():.2f}  "
          f"acc={(df.pred_forced==df.answer).mean():.3f}  s/q={df.duration.mean():.1f}  tools/q={df.tools_used.map(len).mean():.1f}")
    return df

def option_audit(runs, res, note=None):
    # Everything the results page needs that comes from run files alone (no GPU, no model): the option audit,
    # the per-question table, the data audit, and then the page itself. `note` replaces the default banner.
    for ens in ['independent', 'full']:
        sh(f'python -m mverify.bench.option_audit --run {runs}/A_test.jsonl --ver {runs}/V_{ens}_A_test.jsonl --out {res}/option_audit_{ens}.json')
    sh(f'python -m mverify.bench.export_table --run-a {runs}/A_test.jsonl --run-b {runs}/B_test.jsonl --ver-full {runs}/V_full_A_test.jsonl '
       f'--ver-indep {runs}/V_independent_A_test.jsonl --data-dir {DATA} --stage {os.path.basename(res)} --out {res}/questions.json')
    if os.path.exists(f'{WORK}/results/audit_test.json'):
        shutil.copy(f'{WORK}/results/audit_test.json', f'{res}/audit_test.json')
    if os.path.exists(f'{res}/demo_data.json'):
        sh(f'python -m mverify.demo.build --stage-dir {res} --out {res}/index.html' + (f' --results-note "{note}"' if note else ''))

def pipeline(split_file, runs, res, note, seed_from=None):
    # A (tune, test) -> B (test) -> tune policy -> verify = C -> analyze -> demo page
    os.makedirs(runs, exist_ok=True); os.makedirs(res, exist_ok=True)
    c = f'{COMMON} --split-file {split_file}'
    if seed_from:   # reuse answers already computed in Stage 1 (same questions, setup and model)
        for f in ['A_tune.jsonl', 'A_test.jsonl', 'B_test.jsonl']:
            if os.path.exists(f'{seed_from}/{f}') and not os.path.exists(f'{runs}/{f}'):
                shutil.copy(f'{seed_from}/{f}', f'{runs}/{f}'); print('reusing', f, 'from Stage 1')
    # setups A and B: the slow part, one agent run per question
    sh(f'python -m mverify.bench.run {c} --split tune --setup A --out {runs}/A_tune.jsonl')
    run_stats(f'{runs}/A_tune.jsonl')
    sh(f'python -m mverify.bench.run {c} --split test --setup A --out {runs}/A_test.jsonl')
    sh(f'python -m mverify.bench.run {c} --split test --setup B --out {runs}/B_test.jsonl')
    for s in ['A', 'B']:   # one retry pass for infrastructure errors (timeouts etc.)
        sh(f'python -m mverify.bench.run {c} --split test --setup {s} --retry-errors --out {runs}/{s}_test.jsonl')
        run_stats(f'{runs}/{s}_test.jsonl')
    # setup C: thresholds chosen on tune only, then applied once to test
    sh(f'python -m mverify.bench.tune --data-dir {DATA} --run {runs}/A_tune.jsonl --ensemble independent --out {res}/policy.json')
    for ens in ['full', 'independent']:
        sh(f'python -m mverify.bench.verify_runs --data-dir {DATA} --run {runs}/A_test.jsonl --ensemble {ens} --policy {res}/policy.json --out {runs}/V_{ens}_A_test.jsonl')
    sh(f'python -m mverify.bench.verify_runs --data-dir {DATA} --run {runs}/B_test.jsonl --ensemble independent --policy {res}/policy.json --out {runs}/V_independent_B_test.jsonl')
    sh(f'python -m mverify.bench.analyze --run-a {runs}/A_test.jsonl --run-b {runs}/B_test.jsonl --ver-full {runs}/V_full_A_test.jsonl '
       f'--ver-indep {runs}/V_independent_A_test.jsonl --ver-b {runs}/V_independent_B_test.jsonl --out {res}/results.json')
    # demo page: sample cases read by the same model, benchmark numbers, worked ChestAgentBench examples
    sh(f'python -m mverify.demo.export --vlm openai --model {MODEL} --base-url {BASE_URL} --ensemble independent --bench-examples '
       f'--bench-data {DATA} --bench-run-a {runs}/A_test.jsonl --bench-run-b {runs}/B_test.jsonl --bench-ver {runs}/V_independent_A_test.jsonl --out {res}/demo_data.json')
    option_audit(runs, res, note)   # option audit, question table, data audit, then the page
    r = json.load(open(f'{res}/results.json'))
    print(f"\\n{r['n_questions']} test questions / {r['n_cases']} cases")
    for k, v in r['setups'].items():
        sel = v['selective_accuracy']
        print(f"  {k:42s} acc {v['accuracy']:.3f}  coverage {v['coverage']:.3f}  selective {'n/a' if sel is None else f'{sel:.3f}'}")
    print('Demo page:', f'{res}/index.html')
""")
md("""
## 7. Stage 1: smoke subset (A, B and C end to end)
A small slice of the frozen split: whole cases, stratified by category, and every smoke question is also in the full split. It checks that the backbone, the tool calls and the verifier work on real data, gives the first real numbers, and builds the demo page from them.

With the default sizes (about 40 tune + 100 test questions) this is roughly 240 agent runs. The A-tune stats are printed first and include seconds per question; if that is too slow, stop the cell, lower the sizes, delete `splits/cab_smoke.json` and the `smoke` run folder, and rerun.

About 100 test questions give wide confidence intervals. The page says so in its banner.
""")
code("""
SMOKE_TUNE, SMOKE_TEST = 40, 100
SMOKE_SPLIT = f'{WORK}/splits/cab_smoke.json'
if not os.path.exists(SMOKE_SPLIT):   # frozen once, like the main split
    sh(f'python -m mverify.bench.smoke_split --data-dir {DATA} --split-file {SPLIT} --out {SMOKE_SPLIT} --tune {SMOKE_TUNE} --test {SMOKE_TEST}')
sm = json.load(open(SMOKE_SPLIT)); n_sm = sm['test']['n_questions']
print('smoke split:', {k: sm[k]['n_questions'] for k in ('tune', 'test')})
SMOKE_RUNS, SMOKE_RES = f'{WORK}/runs/{TAG}/smoke', f'{WORK}/results/{TAG}/smoke'
pipeline(SMOKE_SPLIT, SMOKE_RUNS, SMOKE_RES,
         note=f"Smoke run: {n_sm} ChestAgentBench test questions, backbone {MODEL}. Small sample, wide intervals; not the final benchmark.")
""")
md("""
### Rebuild the page for a run that is already finished
The pipeline above now runs this itself. If your Stage 1 finished before these steps existed, run this cell: it needs only the saved run files (no GPU, a few seconds). It writes the option audit, the per-question table and a rebuilt `index.html` next to your results, and keeps your real model's text in the Cases tab. It asks whether the verifier can tell the correct option from the wrong ones, which does not depend on how good the backbone is.
""")
code("""
option_audit(SMOKE_RUNS, SMOKE_RES)
""")
md("""
### Look at the Stage 1 page
Download `results/<model>/smoke/index.html` from Drive and open it in a browser. Section 9 collects the files for a GitHub repo.
""")
code("""
from google.colab import files
files.download(f'{SMOKE_RES}/index.html')
""")
md("""
## 8. Stage 2: full run (≈1,000 test + 200 tune questions)
The same pipeline on the whole frozen split. Answers from Stage 1 are copied in and reused, so those questions are not asked again. Expect many hours over several Colab sessions: after each disconnect, rerun the first cell and sections 1, 2, 5 and 6, then this cell, and it continues where it stopped. The policy is re-tuned on all tune questions, so the verifier, results and page are rebuilt for this stage.

If time runs short, the minimum useful result is A on tune and test.
""")
code("""
RUN_FULL = False    # set to True once the Stage 1 page and numbers look right; this takes many hours
FULL_RUNS, FULL_RES = f'{WORK}/runs/{TAG}/full', f'{WORK}/results/{TAG}/full'
if RUN_FULL:
    n_full = json.load(open(SPLIT))['test']['n_questions']
    pipeline(SPLIT, FULL_RUNS, FULL_RES, seed_from=SMOKE_RUNS,
             note=f"Full run: {n_full} ChestAgentBench test questions (frozen stratified subset), backbone {MODEL}.")
else:
    print('Stage 2 not started: set RUN_FULL = True to run it.')
""")
md("""
## 9. Files for the repo
Copies the small, shareable outputs of each finished stage into one zip: the page, `results.json`, `policy.json`, `demo_data.json`, plus the option audit and the data audit. The raw `runs/` files and the dataset stay on Drive. The page shows ChestAgentBench questions and images (Eurorad, CC BY-NC-SA 4.0), so the repo has to keep the attribution and the same licence for those files and stay non-commercial.
""")
code("""
OUT = f'{WORK}/for_repo/{TAG}'
for stage in ['smoke', 'full']:
    res = f'{WORK}/results/{TAG}/{stage}'
    if os.path.exists(f'{res}/index.html'):
        os.makedirs(f'{OUT}/{stage}', exist_ok=True)
        for f in ['index.html', 'results.json', 'policy.json', 'demo_data.json', 'questions.json', 'audit_test.json', 'option_audit_independent.json', 'option_audit_full.json']:
            if os.path.exists(f'{res}/{f}'):
                shutil.copy(f'{res}/{f}', f'{OUT}/{stage}/{f}')
        print('copied', stage)
sh(f'cd {WORK}/for_repo && rm -f {TAG}.zip && zip -qr {TAG}.zip {TAG}')
files.download(f'{WORK}/for_repo/{TAG}.zip')
""")
nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}}
for c in nb["cells"]:
    c["source"] = [l + "\n" for l in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
json.dump(nb, open("colab/medrax_verified.ipynb", "w"), indent=1)
print(len(cells), "cells")
