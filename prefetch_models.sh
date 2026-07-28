#!/usr/bin/env bash
# Pre-pull model weights before starting the API server.
#
# Why you want this: by default the server lazy-loads weights on the first
# generation request. That's fine for a laptop, but on a production host it
# means the first customer to hit Generate waits out a multi-gigabyte
# download. Run this once at deploy time (or as a container init step) so
# the server comes up already warm.
#
# Weights are NOT stored in git — they live on Hugging Face and are pulled
# to ./checkpoints/ here. That directory should stay gitignored.
#
# Usage:
#   ./prefetch_models.sh                      # default (upstream public repos)
#   ACESTEP_MODEL_REPO_OVERRIDES=configs/model_repos/laki-muz.json \
#     HF_TOKEN=hf_xxx ./prefetch_models.sh    # private mirror
#
# Optional:
#   MODELS="acestep-v15-xl-turbo"   space-separated extra variants to pull
#                                   beyond the core bundle
#   CHECKPOINT_DIR=/data/checkpoints

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CHECKPOINT_DIR="${CHECKPOINT_DIR:-$SCRIPT_DIR/checkpoints}"
MODELS="${MODELS:-}"

PYTHON_BIN="${PYTHON_BIN:-python}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python3"
fi

echo "==> Prefetching model weights"
echo "    checkpoints: $CHECKPOINT_DIR"

if [[ -n "${ACESTEP_MODEL_REPO_OVERRIDES:-}" ]]; then
  echo "    repo source: override via ACESTEP_MODEL_REPO_OVERRIDES=$ACESTEP_MODEL_REPO_OVERRIDES"
  if [[ -z "${HF_TOKEN:-}${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
    echo "    WARNING: no HF_TOKEN set. If the override points at private" >&2
    echo "             repos, the download will fail with 401/404." >&2
  fi
else
  echo "    repo source: upstream defaults"
fi

mkdir -p "$CHECKPOINT_DIR"

# The core bundle (default DiT + VAE + text encoder + LM) arrives as one
# snapshot, so pulling any one of its components fetches the whole thing.
"$PYTHON_BIN" - "$CHECKPOINT_DIR" "$MODELS" <<'PY'
import sys

checkpoint_dir, extra_models = sys.argv[1], sys.argv[2].split()

from acestep.api.model_download import ensure_model_downloaded

targets = ["acestep-v15-turbo"] + extra_models

for name in targets:
    print(f"--> {name}")
    path = ensure_model_downloaded(name, checkpoint_dir)
    print(f"    ready: {path}")
PY

echo "==> Done. Start the server with ACESTEP_NO_INIT=false to load these at boot."
