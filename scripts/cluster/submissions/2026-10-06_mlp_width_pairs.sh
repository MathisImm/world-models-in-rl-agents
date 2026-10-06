#!/bin/bash
# MLP probes on the width twins and their 64-unit partners (TinyFat, CPU; 6 October; results tree R.1, R.10). The
# width-matched contrast shows the 256-unit twins carry more *linearly* decodable memory than their own 64-dimensional
# projection, but a ridge probe cannot tell more information from more linearly laid-out information: the 64-unit
# partner may hold the same memory in a form a linear read-out cannot reach. If the MLP closes the gap between partner
# and twin, the width effect is readability, not content. Same records, targets and baselines as the probe rounds (c and
# c shuffled joined to the frame for the position family, to an 8-frame buffer for the memory targets), ages 16-64, on
# the pools the ridge results came from (twins arch_4ed59e7; tile partners sweep64; regrowth partners hist32).
# Unstructured 16 has no 64-unit partner yet (L2.3.c) and is left out.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
OUT=$W/mlp_width_$V; mkdir -p $OUT
MLP=(--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3
     --mlp-weight-decays 0,1e-3,1e-2)
n=0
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
      "${SB[@]}" --job-name=mlpp${age}_$tag scripts/cluster/mt2_probe_tinyfat.slurm episode_probes --episodes-dir $ep \
        --config-path $cfg --run-id $run --ckp 5000 --record-set fixed --fixed-age $age \
        --targets position,spawn_position,spawn_offset --inputs c+obs,c_shuffled+obs --split-seed 0 \
        --queries-per-class 3 --query-dim 16 --models mlp --refits 1 "${MLP[@]}" \
        --out-dir $OUT/position/age_$age/$run >/dev/null
      targets=past_offset_8,past_offset_16,nearest_water,nearest_foliage
      (( age >= 32 )) && targets=$targets,past_offset_32
      "${SB[@]}" --job-name=mlpm${age}_$tag scripts/cluster/mt2_probe_tinyfat.slurm memory_probes --episodes-dir $ep \
        --config-path $cfg --run-id $run --ckp 5000 --record-set fixed --fixed-age $age --targets $targets \
        --inputs c+obs_hist8,c_shuffled+obs_hist8 --models mlp --patch-radius 3 --split-seed 0 --refits 1 \
        --query-dim 16 "${MLP[@]}" --out-dir $OUT/memory/age_$age/$run >/dev/null
      n=$((n+2))
    done
  done
done
echo "submitted $n MLP probe jobs to $OUT"
