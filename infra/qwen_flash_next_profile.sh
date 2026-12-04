#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec sbatch infra/qwen_flash_next.sh --steps 2 "$@" --wandb-profile
