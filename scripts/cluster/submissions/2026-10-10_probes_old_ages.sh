#!/bin/bash
# Probes beyond age 64 and the memory targets beyond the current view (TinyFat, CPU; 10 October; results tree I.1.c,
# I.2). Same probes, inputs and settings as the probe rounds at 2,000 (2026-10-05_trained_2000.sh, B seeds 1-5;
# 2026-10-06_act1_controls.sh, the memoryless control), on the same pools (no new collection: the pools store fixed-age
# records at 8, 16, 24, 31, 32, 64, 128 and 256 for every life that reaches them; 38-42 % of B lives reach 128,
# 16-21 % of the memoryless ones).
#   1. ages 128 and 256: the position family beyond the view, and the memory targets beyond 8/16/32-view buffers and
#      beyond the current view (c+obs against c_shuffled+obs), B and memoryless;
#   2. ages 16, 32 and 64: the memory targets beyond the current view only (not in the 2,000 rounds, which used the
#      buffers), so Fig. 2b can show beyond the view next to beyond the last 32 views.
# Results go to their own root; probe_round2000_fa99519 and probe_round_nomem2000_73fe140 are not touched.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
PR=$W/probe_ages_$V; mkdir -p "$PR"
MLP="--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"
POS_IN=c,obs,none,c+obs,c_shuffled+obs,path32_spawn
BUF=obs_hist8,c+obs_hist8,c_shuffled+obs_hist8,obs_hist16,c+obs_hist16,c_shuffled+obs_hist16,obs_hist32,c+obs_hist32,c_shuffled+obs_hist32
VIEW=c,obs,none,c+obs,c_shuffled+obs
MEM_T=past_offset_8,past_offset_16,past_offset_32,nearest_water,nearest_foliage
PRB=scripts/cluster/mt2_probe_tinyfat.slurm
n=0
sub() {
  sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=$1 "${@:2}" >/dev/null
  n=$((n + 1))
}
for spec in "B $W/seeds2000_509ef6e mt2_s64_structds_tiles0064" "nm $W/nomem2000_73fe140 mt2_s64_structds_tiles0064_nomem"; do
  read -r tag root base <<< "$spec"
  for s in 1 2 3 4 5; do
    run=${base}_s$s; cfg=configs/mt2/sweep64/$run.yaml; ep=$root/activations/episodes/${run}_002000/pool
    [[ -d $ep && -f $cfg ]] || { echo "ERROR: pool or config missing for $run" >&2; exit 1; }
    for age in 128 256; do
      sub tp${age}_${tag}$s $PRB episode_probes --episodes-dir $ep --config-path $cfg --run-id $run --ckp 2000 \
        --record-set fixed --fixed-age $age --targets position,spawn_position,spawn_offset --inputs $POS_IN \
        --split-seed 0 --queries-per-class 3 --query-dim 16 --models ridge_coord --refits 1 $MLP \
        --out-dir $PR/position/age_$age/${run}_002000
      sub tm${age}_${tag}$s $PRB memory_probes --episodes-dir $ep --config-path $cfg --run-id $run --ckp 2000 \
        --record-set fixed --fixed-age $age --targets $MEM_T --inputs $VIEW,$BUF --models ridge --patch-radius 3 \
        --split-seed 0 --refits 1 --query-dim 16 $MLP --out-dir $PR/memory/age_$age/${run}_002000
    done
    for age in 16 32 64; do
      t=$MEM_T; (( age < 32 )) && t=past_offset_8,past_offset_16,nearest_water,nearest_foliage
      sub tv${age}_${tag}$s $PRB memory_probes --episodes-dir $ep --config-path $cfg --run-id $run --ckp 2000 \
        --record-set fixed --fixed-age $age --targets $t --inputs $VIEW --models ridge --patch-radius 3 \
        --split-seed 0 --refits 1 --query-dim 16 $MLP --out-dir $PR/memory_view/age_$age/${run}_002000
    done
  done
done
echo "submitted $n jobs -> $PR"
