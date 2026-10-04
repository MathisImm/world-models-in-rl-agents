#!/usr/bin/env bash
# Submit mt2 training runs, one chain of 24 h jobs per config (Alex by default).
#
# Usage (from the repository checkout on the cluster frontend):
#   bash scripts/cluster/mt2_submit.sh <max_jobs> configs/mt2/<set>/<run>.yaml [...]
#   e.g. bash scripts/cluster/mt2_submit.sh 1 configs/mt2/pilot/*.yaml
# Other clusters through MT2_SBATCH (the training environment needs ~16 CPU cores per GPU), e.g. TinyGPU:
#   MT2_SBATCH="sbatch.tinygpu --partition=a100 --gres=gpu:a100:1" bash scripts/cluster/mt2_submit.sh 3 configs/...
# A run already training anywhere (lock file refreshed within 10 min) makes the new job exit at its start.
set -euo pipefail
read -r -a SBATCH_CMD <<< "${MT2_SBATCH:-sbatch}"

MAX_JOBS=${1:?number of 24 h jobs allowed per run}
shift
(( $# > 0 )) || { echo "ERROR: no configs given" >&2; exit 1; }
[[ -f scripts/cluster/mt2_train.slurm ]] || { echo "ERROR: run from the repository root" >&2; exit 1; }

LOG_DIR=$(sed -n 's|^#SBATCH --output=\(.*\)/%x_%j.log$|\1|p' scripts/cluster/mt2_train.slurm)
[[ -n "$LOG_DIR" ]] || { echo "ERROR: no --output directory in mt2_train.slurm" >&2; exit 1; }
mkdir -p "$LOG_DIR"
for cfg in "$@"; do
  [[ -f "$cfg" ]] || { echo "ERROR: $cfg missing" >&2; exit 1; }
done
for cfg in "$@"; do
  run=$(basename "$cfg" .yaml)
  echo -n "$run: "
  "${SBATCH_CMD[@]}" --job-name "mt2_${run}" scripts/cluster/mt2_train.slurm "$cfg" "$MAX_JOBS" 1
done
