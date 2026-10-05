#!/bin/bash
# The onset of the memory on the reference (Woody, CPU; 5 October): collections and probes of the two early-phase runs
# (mt2_s64_structds_tiles0064_early_s1/s2: the reference's first 50 updates with a checkpoint at every update), at
# 0-4, 6, 8, 10, 12, 15, 20, 25, 30, 40 and 50 updates, with the battery of 2026-10-04_trajectory_checks.sh
# (position family at ages 8/16/32, path offsets and the main-water offset at ages 16/32 with the frame-buffer and
# heading baselines). In the first updates few lives reach age 32; those probes stop with an empty split.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SB=(sbatch --parsable --constraint=icx)
RUNS=$W/runs
MLP=(--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3
     --mlp-weight-decays 0,1e-3,1e-2)
POS_INPUTS=c,obs,none,c+obs,c_shuffled+obs,path32_spawn
PATH_INPUTS=c,obs,obs_hist8,obs_hist16,none,c+obs_hist8,c_shuffled+obs_hist8,c+obs_hist16,c_shuffled+obs_hist16,path2,c+path2,c_shuffled+path2
n=0

position_probe() {  # run cfg ckp pool out age model refits [dep]
  local dep=(); [[ -n "${9:-}" ]] && dep=(--dependency=afterok:$9)
  "${SB[@]}" "${dep[@]}" --job-name=tp${6}_$3 scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
    --episodes-dir $4 --config-path $2 --run-id $1 --ckp $3 --record-set fixed --fixed-age $6 \
    --targets position,spawn_position,spawn_offset --inputs ${10:-$POS_INPUTS} --models $7 --split-seed 0 \
    --refits $8 --queries-per-class 3 --query-dim 16 "${MLP[@]}" --out-dir $5 >/dev/null
  n=$((n+1))
}
path_probe() {      # run cfg ckp pool out age model refits inputs targets [dep]
  local dep=(); [[ -n "${11:-}" ]] && dep=(--dependency=afterok:${11})
  "${SB[@]}" "${dep[@]}" --job-name=tm${6}_$3 scripts/cluster/mt2_probe_tinyfat.slurm memory_probes \
    --episodes-dir $4 --config-path $2 --run-id $1 --ckp $3 --record-set fixed --fixed-age $6 \
    --targets ${10} --inputs $9 --models $7 --patch-radius 3 --split-seed 0 --refits $8 --query-dim 16 "${MLP[@]}" \
    --out-dir $5 >/dev/null
  n=$((n+1))
}

battery() {         # run cfg root ckp...
  local run=$1 cfg=$2 root=$3; shift 3
  for ckp in "$@"; do
    c6=$(printf %06d $ckp); ep=$root/activations/episodes/${run}_$c6/pool
    [[ -f $RUNS/$run/model_$c6.pt ]] || { echo "ERROR: $RUNS/$run/model_$c6.pt missing" >&2; exit 1; }
    [[ -e $root/activations/episodes/${run}_$c6 ]] && { echo "ERROR: $root already holds ${run}_$c6" >&2; exit 1; }
    col=$("${SB[@]}" --job-name=tc_$ckp scripts/cluster/mt2_collect_tinyfat.slurm \
          $run $ckp $RUNS $cfg $root 800 8 8,16,32,64 7 config 32)
    for age in 8 16 32; do
      position_probe $run $cfg $ckp $ep $root/probes/position/age_$age/${run}_$c6 $age ridge_coord 1 $col
    done
    for age in 16 32; do
      path_probe $run $cfg $ckp $ep $root/probes/path/age_$age/${run}_$c6 $age ridge 1 $PATH_INPUTS \
        past_offset_8,past_offset_16,home_water $col
    done
  done
}

for s in 1 2; do
  battery mt2_s64_structds_tiles0064_early_s$s configs/mt2/sweep64/mt2_s64_structds_tiles0064_early_s$s.yaml \
    $W/trainlen_early_s${s}_$V 0 1 2 3 4 6 8 10 12 15 20 25 30 40 50
done
echo "submitted $n probe jobs and 30 collections"
