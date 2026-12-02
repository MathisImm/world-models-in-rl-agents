#!/bin/bash -l
#SBATCH --job-name=mt2_probe
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --output=../logs/mt2/probe_%x_%j.log
# Logs: ../logs/mt2, relative to the submit directory (the checkout); create it before submitting.
#SBATCH --export=NONE
#
# Run a probe module on TinyFat, CPU only: episode_probes (position, body state, tile-type queries) or memory_probes
# (map patches, food state, remembered resources). The first argument names the module, every further argument is
# passed through; device and threads are set here. Submit from the TinyGPU/TinyFat frontend with sbatch.tinyfat, e.g.
#
#   sbatch.tinyfat --job-name=probe_s64 scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
#       --episodes-dir <root>/activations/episodes/mt2_s64_structds_tiles0064_s1_002000/pool \
#       --config-path configs/mt2/sweep64/mt2_s64_structds_tiles0064_s1.yaml --run-id mt2_s64_structds_tiles0064_s1 --ckp 2000 \
#       --record-set sampled --targets position,hp,food,water,tile_type --inputs c,h,obs,enc_obs,tile_obs,enc_tiles,none \
#       --models ridge_coord,mlp --split-seed 0 --refits 3 --queries-per-class 3 --query-dim 16 \
#       --mlp-max-epochs 100 --mlp-patience 10 --rff-dim 2048 --out-dir <root>/probes/mt2_s64_structds_tiles0064_s1_002000
#
# Relative paths are relative to the repository checkout.
# 24 CPUs, not 32: the broadwell256 and long256 nodes have 24 cores, and with 32 a job can only wait for the busy
# work partition.
set -euo pipefail
unset SLURM_EXPORT_ENV

MODULE=${1:?probe module: episode_probes, memory_probes, behaviour, linear_readout, steer_logits or verify_outputs}
shift
case "$MODULE" in
    episode_probes|memory_probes) DEVICE_ARGS=(--device cpu --threads "$SLURM_CPUS_PER_TASK") ;;
    behaviour|linear_readout|steer_logits|verify_outputs) DEVICE_ARGS=() ;;  # numpy only
    *) echo "ERROR: unknown probe module $MODULE" >&2; exit 2 ;;
esac
for arg in "$@"; do
    case "$arg" in
        --device|--device=*|--threads|--threads=*) echo "ERROR: $arg is set by this script" >&2; exit 2 ;;
    esac
done

REPO="${MT2_REPO:?set MT2_REPO to the repository checkout (in the cluster login profile: jobs run with --export=NONE)}"
source "${MT2_VENV:?set MT2_VENV to the mt2 venv (in the cluster login profile: jobs run with --export=NONE)}/bin/activate"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd "$REPO"
TIMER=()  # resource report where GNU time exists (Woody work nodes have none)
[[ -x /usr/bin/time ]] && TIMER=(/usr/bin/time -v)
echo "host=$(hostname) cpus=$SLURM_CPUS_PER_TASK commit=$(git describe --always --dirty) start=$(date -Iseconds)"
"${TIMER[@]}" python -m "rlmt_repro.probing.$MODULE" "$@" "${DEVICE_ARGS[@]}"
echo "end=$(date -Iseconds)"
