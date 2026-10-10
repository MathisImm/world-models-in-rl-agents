#!/bin/bash
# The memoryless control beyond 16- and 32-view buffers at ages 16, 32 and 64 (TinyFat, CPU; 10 October; results tree
# I.2.d). The 2,000 round of the control (2026-10-06_act1_controls.sh) fitted the memory targets against 8-view buffers
# only; probe_ages_66607ef added 128 and 256. With these the caption of Fig. 2b-c can state the control's range beyond
# the last 32 views at every age. Same probe and settings; results go to their own root.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
PR=$W/probe_nomem_buffers_$V; mkdir -p "$PR"
MLP="--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"
BUF=obs_hist8,c+obs_hist8,c_shuffled+obs_hist8,obs_hist16,c+obs_hist16,c_shuffled+obs_hist16,obs_hist32,c+obs_hist32,c_shuffled+obs_hist32
n=0
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_nomem_s$s; cfg=configs/mt2/sweep64/$run.yaml
  ep=$W/nomem2000_73fe140/activations/episodes/${run}_002000/pool
  [[ -d $ep && -f $cfg ]] || { echo "ERROR: pool or config missing for $run" >&2; exit 1; }
  for age in 16 32 64; do
    t=past_offset_8,past_offset_16,past_offset_32,nearest_water,nearest_foliage
    (( age < 32 )) && t=past_offset_8,past_offset_16,nearest_water,nearest_foliage
    sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=tb${age}_nm$s \
      scripts/cluster/mt2_probe_tinyfat.slurm memory_probes --episodes-dir $ep --config-path $cfg --run-id $run \
      --ckp 2000 --record-set fixed --fixed-age $age --targets $t --inputs c,obs,none,$BUF --models ridge \
      --patch-radius 3 --split-seed 0 --refits 1 --query-dim 16 $MLP --out-dir $PR/memory/age_$age/${run}_002000 >/dev/null
    n=$((n + 1))
  done
done
echo "submitted $n jobs -> $PR"
