#!/usr/bin/env bash
# Clone MedRAX at the commit this repo was built and tested against, and install what it imports.
#
# MedRAX's pyproject pins numpy<2, which has no wheels for Python 3.13 (current Colab), and lists
# ~50 packages, several of them only for tools we never load (LLaVA-Med, RoentGen, DICOM). So we
# install MedRAX itself with --no-deps, then exactly the third-party packages that `main.py`,
# `medrax/` and `experiments/ace_medrax/` import, plus transformers at MedRAX's pinned commit.
# diffusers and peft are pinned to releases from the same month as that transformers commit
# (Oct 2024); current releases import classes that transformers version does not have.
# This set was checked by importing MedRAX's main.py and running the e2e test on Python 3.13
# with numpy 2.
set -euo pipefail
DEST=${1:-MedRAX}
COMMIT=$(cat "$(dirname "$0")/../MEDRAX_COMMIT")
if [ ! -d "$DEST/.git" ]; then git clone -q https://github.com/bowang-lab/MedRAX.git "$DEST"; fi
git -C "$DEST" fetch --quiet origin && git -C "$DEST" checkout --quiet "$COMMIT"
pip install -q --no-deps -e "$DEST"
pip install -q \
  "transformers @ git+https://github.com/huggingface/transformers.git@88d960937c81a32bfb63356a2e8ecf7999619681" \
  "langchain-core>=0.3" "langchain-openai>=0.2" "langgraph>=0.2" openai tiktoken backoff \
  python-dotenv pandas pydantic pillow requests tqdm shortuuid \
  torchxrayvision scikit-image matplotlib pydicom "diffusers==0.31.0" "peft==0.13.2" accelerate \
  "gradio>=5" fastapi uvicorn
# Fail here, not hours later, if anything MedRAX imports is still missing.
python - "$DEST" <<'PY'
import sys, os
sys.path.insert(0, sys.argv[1]); os.chdir(sys.argv[1])
import numpy, torch, transformers
from main import build_tools                                    # imports every MedRAX tool module
from experiments.ace_medrax.generator import SerializedToolAgent  # used by mverify.bench.run
print(f"imports OK: python {sys.version.split()[0]}, numpy {numpy.__version__}, torch {torch.__version__}, "
      f"transformers {transformers.__version__}, cuda {torch.cuda.is_available()}")
PY
echo "MedRAX at $(git -C "$DEST" rev-parse --short HEAD) installed"
