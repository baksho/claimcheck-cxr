#!/usr/bin/env bash
# Create the GitHub repository and push. Needs the GitHub CLI, logged in:  gh auth login
#   bash scripts/publish_github.sh [owner/]cxr-second-reader
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="${1:-cxr-second-reader}"
DESC="Mandatory second reader for chest X-ray agents: every claim is checked by specialist models, and the agent abstains on disagreement. Built on MedRAX, benchmarked on ChestAgentBench."
TOPICS=(chest-xray medical-imaging medrax agentic-ai vision-language-models selective-prediction abstention uncertainty trustworthy-ai torchxrayvision chestagentbench hallucination-detection)

gh auth status >/dev/null || { echo "Not logged in: run 'gh auth login' first."; exit 1; }
git rev-parse --git-dir >/dev/null 2>&1 || { git init -b main && git add -A && git commit -m "Initial commit"; }

gh repo create "$NAME" --public --source=. --remote=origin --push --description "$DESC"
REPO="$(gh repo view --json nameWithOwner -q .nameWithOwner)"
for t in "${TOPICS[@]}"; do gh repo edit "$REPO" --add-topic "$t"; done
echo "Done: https://github.com/$REPO"
