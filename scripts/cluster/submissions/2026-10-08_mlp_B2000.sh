#!/bin/bash
# MLP probes on the five B seeds at update 2,000 (TinyFat, CPU; 8 October; results tree R.1). Decided 8 October: the
# main Act 1 table reports ridge (coordinate ridge for the position family), and B gets an MLP column next to it as the
# robustness check. Same pools, records, targets and baselines as the probe round (2026-10-05_trained_2000.sh): c and c
# shuffled joined to the frame for the position family (ages 8-64), to an 8-frame buffer for the path and resource
# targets (ages 16-64). MLP settings as in 2026-10-06_mlp_width_pairs.sh. Read with
# seed_summary.py --root <out> --part position|memory --model mlp.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
S5=$W/seeds2000_509ef6e; OUT=$W/mlp_B2000_$V; mkdir -p $OUT
MLP=(--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3
     --mlp-weight-decays 0,1e-3,1e-2)
n=0
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml; ep=$S5/activations/episodes/${run}_002000/pool
  [[ -d $ep && -f $cfg ]] || { echo "ERROR: pool or config missing for $run ($ep)" >&2; exit 1; }
  for age in 8 16 32 64; do
    "${SB[@]}" --job-name=mlpp${age}_B$s scripts/cluster/mt2_probe_tinyfat.slurm episode_probes --episodes-dir $ep \
      --config-path $cfg --run-id $run --ckp 2000 --record-set fixed --fixed-age $age \
      --targets position,spawn_position,spawn_offset --inputs c+obs,c_shuffled+obs --split-seed 0 \
      --queries-per-class 3 --query-dim 16 --models mlp --refits 1 "${MLP[@]}" \
      --out-dir $OUT/position/age_$age/${run}_002000 >/dev/null
    n=$((n+1))
    (( age == 8 )) && continue
    targets=past_offset_8,past_offset_16,nearest_water,nearest_foliage
    (( age >= 32 )) && targets=$targets,past_offset_32
    "${SB[@]}" --job-name=mlpm${age}_B$s scripts/cluster/mt2_probe_tinyfat.slurm memory_probes --episodes-dir $ep \
      --config-path $cfg --run-id $run --ckp 2000 --record-set fixed --fixed-age $age --targets $targets \
      --inputs c+obs_hist8,c_shuffled+obs_hist8 --models mlp --patch-radius 3 --split-seed 0 --refits 1 \
      --query-dim 16 "${MLP[@]}" --out-dir $OUT/memory/age_$age/${run}_002000 >/dev/null
    n=$((n+1))
  done
done
echo "submitted $n MLP probe jobs to $OUT"
