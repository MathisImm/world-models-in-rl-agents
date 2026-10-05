#!/bin/bash
# Width-matched contrast on the seven 256-unit twins (TinyFat, CPU; 5 October; results tree R.10), and the 64-unit
# retention partner of unstructured 256 (L2.3.d).
#   * A probe on 256 dimensions may read more of the same information than one on 64, and the shuffled control matches
#     dimensions only within a width. Here the twin's state is projected to 64 dimensions (PCA fitted on the training
#     split, and a fixed random projection) and joined to X, against the same projection shuffled within the split:
#     position family beyond the frame, path offsets and remembered resources beyond an 8-frame buffer, ages 16-64.
#   * Retention for the 64-unit unstructured 256 run: its sweep pool keeps 8 frames, so the replay uses the 32-frame
#     pool (hist32, 1,200 episodes; the replay draws at most 3,000 states either way).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
OUT=$W/width_matched_$V; RET=$W/retention_width_$V; mkdir -p $OUT $RET
MLP=(--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3
     --mlp-weight-decays 0,1e-3,1e-2)
POS_IN=c_pca64+obs,c_pca64_shuffled+obs,c_rand64+obs,c_rand64_shuffled+obs
MEM_IN=c_pca64+obs_hist8,c_pca64_shuffled+obs_hist8,c_rand64+obs_hist8,c_rand64_shuffled+obs_hist8
n=0
for run in mt2_s64_structds_regrow0125_h256_s1 mt2_s64_structds_regrow2000_h256_s1 mt2_s64_structds_tiles0016_h256_s1 \
           mt2_s64_structds_tiles0064_h256_s1 mt2_s64_unstr_regrow2000_h256_s1 mt2_s64_unstr_tiles0016_h256_s1 \
           mt2_s64_unstr_tiles0256_h256_s1; do
  ep=$W/arch_4ed59e7/activations/episodes/${run}_005000/pool; cfg=configs/mt2/sweep64/$run.yaml
  [[ -d $ep ]] || { echo "ERROR: $ep missing" >&2; exit 1; }
  tag=$(echo $run | sed -E 's/mt2_s64_//; s/_h256_s1//')
  for age in 16 32 64; do
    "${SB[@]}" --job-name=wmp${age}_$tag scripts/cluster/mt2_probe_tinyfat.slurm episode_probes --episodes-dir $ep \
      --config-path $cfg --run-id $run --ckp 5000 --record-set fixed --fixed-age $age \
      --targets position,spawn_position,spawn_offset --inputs $POS_IN --split-seed 0 --queries-per-class 3 \
      --query-dim 16 --models ridge_coord --refits 1 "${MLP[@]}" --out-dir $OUT/position/age_$age/$run >/dev/null
    targets=past_offset_8,past_offset_16,nearest_water,nearest_foliage
    (( age >= 32 )) && targets=past_offset_8,past_offset_16,past_offset_32,nearest_water,nearest_foliage
    "${SB[@]}" --job-name=wmm${age}_$tag scripts/cluster/mt2_probe_tinyfat.slurm memory_probes --episodes-dir $ep \
      --config-path $cfg --run-id $run --ckp 5000 --record-set fixed --fixed-age $age --targets $targets \
      --inputs $MEM_IN --models ridge --patch-radius 3 --split-seed 0 --refits 1 --query-dim 16 "${MLP[@]}" \
      --out-dir $OUT/memory/age_$age/$run >/dev/null
    n=$((n+2))
  done
done
run=mt2_s64_unstr_tiles0256_s1; ep=$W/hist32/activations/episodes/${run}_005000/pool
[[ -d $ep ]] || { echo "ERROR: $ep missing" >&2; exit 1; }
ro=$("${SB[@]}" --job-name=ro_u256_64 scripts/cluster/mt2_probe_tinyfat.slurm linear_readout --episodes-dir $ep \
     --config-path configs/mt2/sweep64/$run.yaml --run-id $run --ckp 5000 --split-seed 0 --record-set sampled \
     --input c --seed 0 --out-csv $RET/${run}_readout_c.csv --save-readout $RET/${run}_readout_c.npz)
"${SB[@]}" --dependency=afterok:${ro%;*} --job-name=rr_u256_64 scripts/cluster/mt2_analysis_tinyfat.slurm \
  retention_replay.py --episodes-dir $ep --checkpoint $W/runs/$run/model_005000.pt --readout $RET/${run}_readout_c.npz \
  --fixed-age 16 --horizons 1,4,8,16 --out-csv $RET/${run}_age16.csv >/dev/null
echo "submitted $n width-matched probe jobs to $OUT and 2 retention jobs to $RET"
