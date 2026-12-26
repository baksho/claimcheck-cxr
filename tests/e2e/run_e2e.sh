#!/usr/bin/env bash
# Whole pipeline on a fake 8-question benchmark with a mock LLM server (no GPU, no model).
# Needs MedRAX cloned (scripts/setup_medrax.sh) and the TorchXRayVision weights.
#   bash tests/e2e/run_e2e.sh /path/to/MedRAX
set -euo pipefail
MEDRAX=${1:?path to MedRAX}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
W=$(mktemp -d)
export PYTHONPATH="$ROOT${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}"
python "$ROOT/tests/e2e/mock_llm.py" 8765 & MOCK=$!; trap 'kill $MOCK' EXIT; sleep 1
python "$ROOT/tests/e2e/make_fake_bench.py" "$W/data"
python -m mverify.bench.prepare_images --data-dir "$W/data"
cd "$W"
python -m mverify.bench.subset --data-dir data --out split.json --test 5 --tune 3
C="--medrax-dir $MEDRAX --data-dir data --split-file split.json --model mock --base-url http://127.0.0.1:8765/v1 --tools ChestXRayClassifierTool,ChestXRaySegmentationTool --device cpu"
python -m mverify.bench.run $C --split tune --setup A --out runs/A_tune.jsonl
python -m mverify.bench.run $C --split test --setup A --out runs/A_test.jsonl
python -m mverify.bench.run $C --split test --setup B --out runs/B_test.jsonl
python -m mverify.bench.audit_data --data-dir data --split-file split.json --split test --out results/audit.json > /dev/null
python -m mverify.bench.tune --data-dir data --run runs/A_tune.jsonl --ensemble independent --out results/policy.json
for E in full independent; do
  python -m mverify.bench.verify_runs --data-dir data --run runs/A_test.jsonl --ensemble $E --policy results/policy.json --out runs/V_${E}_A_test.jsonl
done
python -m mverify.bench.verify_runs --data-dir data --run runs/B_test.jsonl --ensemble independent --policy results/policy.json --out runs/V_independent_B_test.jsonl
python -m mverify.bench.analyze --run-a runs/A_test.jsonl --run-b runs/B_test.jsonl --ver-full runs/V_full_A_test.jsonl \
  --ver-indep runs/V_independent_A_test.jsonl --ver-b runs/V_independent_B_test.jsonl --out results/results.json
python -m mverify.bench.option_audit --run runs/A_test.jsonl --ver runs/V_independent_A_test.jsonl --out results/option_audit.json > /dev/null
python -m mverify.demo.export --vlm openai --model mock --base-url http://127.0.0.1:8765/v1 --bench-examples --bench-data data \
  --bench-run-a runs/A_test.jsonl --bench-run-b runs/B_test.jsonl --bench-ver runs/V_independent_A_test.jsonl --out results/demo.json
mkdir -p results/e2e && cp results/results.json results/policy.json results/demo.json results/e2e/ 2>/dev/null
cp results/demo.json results/e2e/demo_data.json
python -m mverify.bench.export_table --run-a runs/A_test.jsonl --run-b runs/B_test.jsonl --ver-full runs/V_full_A_test.jsonl \
  --ver-indep runs/V_independent_A_test.jsonl --data-dir data --stage e2e --out results/e2e/questions.json
python -m mverify.demo.build --stage-dir results/e2e --results-note "Pipeline test with a mock model: not real results." --out demo_test.html
python - <<'PY'
import json
r = json.load(open("results/results.json")); n = r["n_questions"]
assert n >= 3 and "A: MedRAX" in r["setups"] and any(k.startswith("C[") for k in r["setups"]), r.keys()
for l in open("runs/A_test.jsonl"):
    x = json.loads(l); assert x["error"] is None and x["tools_used"], x
print(f"E2E OK: {n} questions through A, B, C; demo at", __import__("os").path.abspath("demo_test.html"))
PY
