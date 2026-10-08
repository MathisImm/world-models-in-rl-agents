#!/bin/bash
# The position-family MLP as a coordinate regression (TinyFat, CPU; 8 October; results tree R.1). The MLP checks of
# 2026-10-06_mlp_width_pairs.sh and 2026-10-08_mlp_B2000.sh fitted position, spawn cell and spawn offset with the
# class-based MLP (a classifier over cells per coordinate) - the probe type that fails the path-plus-spawn control -
# while the primary probe is a coordinate regression (ridge_coord). On B its shuffled control erred above the constant
# predictor (position 17.9 against 14.0 tiles at age 8), so those gains are not interpretable. mlp_coord is the
# same MLP regressing the coordinates (Huber on standardised coordinates, rounded to the grid as ridge_coord). Reruns,
# same records and inputs plus "none" for the constant predictor:
#   1. B seeds 1-5 at 2,000, ages 8-64 (the appendix MLP column);
#   2. the six width pairs at 5,000, ages 16-64 (the width check's spawn-offset part; the path part was a regression).
# Read with seed_summary.py / width_pairs.py --model mlp (probe_summary reads mlp_coord for the position family).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
MLP=(--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3
     --mlp-weight-decays 0,1e-3,1e-2)
n=0
probe() {  # name pool cfg run ckp age out
  "${SB[@]}" --job-name=$1 scripts/cluster/mt2_probe_tinyfat.slurm episode_probes --episodes-dir $2 \
    --config-path $3 --run-id $4 --ckp $5 --record-set fixed --fixed-age $6 \
    --targets position,spawn_position,spawn_offset --inputs c+obs,c_shuffled+obs,none --split-seed 0 \
    --queries-per-class 3 --query-dim 16 --models mlp_coord --refits 1 "${MLP[@]}" --out-dir $7 >/dev/null
  n=$((n+1))
}
# 1. B at 2,000
OUT=$W/mlp_coord_B2000_$V; mkdir -p $OUT
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml
  ep=$W/seeds2000_509ef6e/activations/episodes/${run}_002000/pool
  [[ -d $ep && -f $cfg ]] || { echo "ERROR: pool or config missing for $run" >&2; exit 1; }
  for age in 8 16 32 64; do
    probe mcB${s}_$age $ep $cfg $run 2000 $age $OUT/position/age_$age/${run}_002000
  done
done
# 2. the width pairs at 5,000 (pools as in 2026-10-06_mlp_width_pairs.sh)
OUT=$W/mlp_coord_width_$V; mkdir -p $OUT
for spec in structds_regrow0125:hist32 structds_regrow2000:hist32 structds_tiles0016:sweep64 \
            structds_tiles0064:sweep64 unstr_regrow2000:hist32 unstr_tiles0256:sweep64; do
  k=${spec%%:*}; partner_dir=${spec##*:}
  for run in mt2_s64_${k}_h256_s1 mt2_s64_${k}_s1; do
    if [[ $run == *_h256_* ]]; then ep=$W/arch_4ed59e7/activations/episodes/${run}_005000/pool
    else ep=$W/$partner_dir/activations/episodes/${run}_005000/pool; fi
    cfg=configs/mt2/sweep64/$run.yaml
    [[ -d $ep && -f $cfg ]] || { echo "ERROR: pool or config missing for $run ($ep)" >&2; exit 1; }
    tag=$(echo $run | sed -E 's/mt2_s64_//; s/_s1$//')
    for age in 16 32 64; do
      probe mcw${age}_$tag $ep $cfg $run 5000 $age $OUT/position/age_$age/$run
    done
  done
done
echo "submitted $n mlp_coord probe jobs: mlp_coord_B2000_$V, mlp_coord_width_$V"
