#!/bin/bash
# The main water (home_water: the water cell drunk from in the most bouts so far, on records with no water in view)
# as a memory-probe target (TinyFat, CPU; 10 October; results tree I.2.e). The Act 3 pre-return patches are scored
# toward the main water and the Results open with returns to it, so Act 1 gets the memory counterpart: ages 16, 32, 64,
# 128 and 256, beyond the current view and beyond 8/16/32-view buffers, B seeds 1-5 and the memoryless control, same
# probe and settings as 2026-10-10_probes_old_ages.sh. Lives without a main water yet drop out of the records.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
PR=$W/probe_home_$V; mkdir -p "$PR"
MLP="--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"
BUF=obs_hist8,c+obs_hist8,c_shuffled+obs_hist8,obs_hist16,c+obs_hist16,c_shuffled+obs_hist16,obs_hist32,c+obs_hist32,c_shuffled+obs_hist32
VIEW=c,obs,none,c+obs,c_shuffled+obs
PRB=scripts/cluster/mt2_probe_tinyfat.slurm
n=0
for spec in "B $W/seeds2000_509ef6e mt2_s64_structds_tiles0064" "nm $W/nomem2000_73fe140 mt2_s64_structds_tiles0064_nomem"; do
  read -r tag root base <<< "$spec"
  for s in 1 2 3 4 5; do
    run=${base}_s$s; cfg=configs/mt2/sweep64/$run.yaml; ep=$root/activations/episodes/${run}_002000/pool
    [[ -d $ep && -f $cfg ]] || { echo "ERROR: pool or config missing for $run" >&2; exit 1; }
    for age in 16 32 64 128 256; do
      sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=th${age}_${tag}$s $PRB memory_probes \
        --episodes-dir $ep --config-path $cfg --run-id $run --ckp 2000 --record-set fixed --fixed-age $age \
        --targets home_water --inputs $VIEW,$BUF --models ridge --patch-radius 3 --split-seed 0 --refits 1 \
        --query-dim 16 $MLP --out-dir $PR/memory/age_$age/${run}_002000 >/dev/null
      n=$((n + 1))
    done
  done
done
echo "submitted $n jobs -> $PR"
