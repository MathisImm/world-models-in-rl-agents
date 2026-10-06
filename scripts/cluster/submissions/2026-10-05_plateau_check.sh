#!/bin/bash
# Plateau check for the Layer 2 framing (TinyFat, CPU; 5 October; results tree L2.1.c). The sweep stays at 5,000
# (seed 1, "with longer training") only if a sparse map looks the same at 2,000 as at 5,000, as B does after its fall.
# Structured 16 seed 1 at 2,000: a standard collection and the probe-round battery, compared with its 5,000 result.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
run=mt2_s64_structds_tiles0016_s1; cfg=configs/mt2/sweep64/$run.yaml; ROOT=$W/plateau_$V; PR=$W/probe_round2000_$V
[[ -f $W/runs/$run/model_002000.pt ]] || { echo "ERROR: checkpoint missing" >&2; exit 1; }
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
MLP=(--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3
     --mlp-weight-decays 0,1e-3,1e-2)
BUF=obs_hist8,c+obs_hist8,c_shuffled+obs_hist8,obs_hist16,c+obs_hist16,c_shuffled+obs_hist16,obs_hist32,c+obs_hist32,c_shuffled+obs_hist32
col=$("${SB[@]}" --job-name=col_s16_2000 scripts/cluster/mt2_collect_tinyfat.slurm $run 2000 $W/runs $cfg $ROOT 2400 8 \
      8,16,24,31,32,64,128,256 7 config 32); col=${col%;*}
ep=$ROOT/activations/episodes/${run}_002000/pool
for age in 8 16 32 64; do
  "${SB[@]}" --dependency=afterok:$col --job-name=tp${age}_s16_2000 scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
    --episodes-dir $ep --config-path $cfg --run-id $run --ckp 2000 --record-set fixed --fixed-age $age \
    --targets position,spawn_position,spawn_offset --inputs c,obs,none,c+obs,c_shuffled+obs,path32_spawn --split-seed 0 \
    --queries-per-class 3 --query-dim 16 --models ridge_coord --refits 1 "${MLP[@]}" \
    --out-dir $PR/position/age_$age/${run}_002000 >/dev/null
done
for age in 16 32 64; do
  t=past_offset_8,past_offset_16,nearest_water,nearest_foliage
  (( age >= 32 )) && t=past_offset_8,past_offset_16,past_offset_32,nearest_water,nearest_foliage
  "${SB[@]}" --dependency=afterok:$col --job-name=tm${age}_s16_2000 scripts/cluster/mt2_probe_tinyfat.slurm memory_probes \
    --episodes-dir $ep --config-path $cfg --run-id $run --ckp 2000 --record-set fixed --fixed-age $age --targets $t \
    --inputs c,obs,none,$BUF --models ridge --patch-radius 3 --split-seed 0 --refits 1 --query-dim 16 "${MLP[@]}" \
    --out-dir $PR/memory/age_$age/${run}_002000 >/dev/null
done
echo "submitted collection $col and 7 probe jobs -> $PR"
