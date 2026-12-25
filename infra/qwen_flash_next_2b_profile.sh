#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec sbatch --mem=64G infra/qwen_flash_next.sh "$@" \
  --config experiments/models_2b/qwen_flash_next_2b.toml --wandb-profile \
  --dataset-path "${QWEN_DATASET_PATH:-/oscar/scratch/szeng26/common-crawl/CC-MAIN-2026-47}"
