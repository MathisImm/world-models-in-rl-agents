#!/bin/bash
# The position family beyond the last 32 views (TinyFat, CPU; 10 October; results tree I.1.c). Fig. 2a showed position
# and spawn offset beyond the current view only; b and c show their targets beyond the view and beyond a 32-view buffer,
# each with its matched memoryless control. These fits give a the same pair: c+obs_hist32 against c_shuffled+obs_hist32,
# B and memoryless, at every probe age (8-256). Same probe and settings as the 2,000 rounds (2026-10-05_trained_2000.sh,
# 2026-10-06_act1_controls.sh, 2026-10-10_probes_old_ages.sh), on the same pools; results go to their own root.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
PR=$W/probe_position_buffer_$V; mkdir -p "$PR"
MLP="--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"
IN=c,obs,none,obs_hist32,c+obs_hist32,c_shuffled+obs_hist32
PRB=scripts/cluster/mt2_probe_tinyfat.slurm
n=0
for spec in "B $W/seeds2000_509ef6e mt2_s64_structds_tiles0064" "nm $W/nomem2000_73fe140 mt2_s64_structds_tiles0064_nomem"; do
  read -r tag root base <<< "$spec"
  for s in 1 2 3 4 5; do
    run=${base}_s$s; cfg=configs/mt2/sweep64/$run.yaml; ep=$root/activations/episodes/${run}_002000/pool
    [[ -d $ep && -f $cfg ]] || { echo "ERROR: pool or config missing for $run" >&2; exit 1; }
    for age in 8 16 32 64 128 256; do
      sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=tq${age}_${tag}$s \
        $PRB episode_probes --episodes-dir $ep --config-path $cfg --run-id $run --ckp 2000 \
        --record-set fixed --fixed-age $age --targets position,spawn_position,spawn_offset --inputs $IN \
        --split-seed 0 --queries-per-class 3 --query-dim 16 --models ridge_coord --refits 1 $MLP \
        --out-dir $PR/position/age_$age/${run}_002000 >/dev/null
      n=$((n + 1))
    done
  done
done
echo "submitted $n jobs -> $PR"
