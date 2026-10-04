#!/bin/bash
# The first probe battery on the sweep, as decided with Mathis on 2026-09-19 (rerun_and_analysis_subplan.md,
# "The sweep probe battery"). Three jobs per condition:
#
#   A  episode_probes   position, spawn_position, spawn_offset, hp, food, water   - Act 1's ladder and its
#                       decomposition, Act 3's body targets, on the ratio-to-baseline metric.
#   B  memory_probes    nearest_water, home_water, nearest_foliage, past_offset_8 - exactly the variables the
#                       interventions write, plus the path control that turned "path avoidance" into momentum.
#   C  linear_readout   c and h - two minutes, and the prerequisite for any Act 2 work on a rung, so it runs
#                       everywhere whether or not that rung is planned for intervention.
#
# What is not here was cut with its own null and control, not for time: tile_type (failed its positive control),
# the map patches (map memory stops there), foliage state (null in probe and steering with a working positive
# control), and the prediction targets (obs matches or beats c on six of eight, so there is no memory advantage).
#
# Only runs that have reached the 5,000-update target are probed, so the ladder is not confounded with training
# length - the thing that made the tiles-45 checkpoint unusable. Runs short of it are named and skipped, not
# silently dropped; re-run this script as more of them finish.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SEED=${SWEEP_SEED:-1}
CKP=${SWEEP_CKP:-5000}
C6=$(printf %06d $CKP)
ROOT=$W/sweep64
O=$ROOT/battery_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"

ready=0; skipped=0
for CONFIG in configs/mt2/sweep64/mt2_s64_*_s${SEED}.yaml; do
  RUN=$(basename $CONFIG .yaml)
  case "$RUN" in *_h256_*) continue;; esac          # architecture twins are a separate comparison
  [[ -f $W/runs/$RUN/model_${C6}.pt ]] || { echo "skip $RUN: not at $CKP updates"; skipped=$((skipped+1)); continue; }
  ready=$((ready+1))
  EP=$ROOT/activations/episodes/${RUN}_${C6}/pool
  tag=$(echo $RUN | sed "s/mt2_s64_//; s/_s${SEED}\$//")

  # The collection every probe reads. Chained so a rung that has none is collected first; one that already has a
  # pool is probed directly.
  if [[ -d $EP ]]; then
    dep=""
  else
    col=$(sbatch.tinyfat --parsable $P --job-name=col_$tag scripts/cluster/mt2_collect_tinyfat.slurm \
      $RUN $CKP $W/runs $CONFIG $ROOT 600 8 8,16,32,64,128,256 7 config 8)
    dep="--dependency=afterok:${col%%;*}"
    echo "$RUN collect ${col%%;*}"
  fi

  a=$(sbatch.tinyfat --parsable $P $dep --job-name=A_$tag scripts/cluster/mt2_probe_tinyfat.slurm \
    episode_probes --episodes-dir $EP --config-path $CONFIG --run-id $RUN --ckp $CKP --record-set sampled \
    --targets position,spawn_position,spawn_offset,hp,food,water \
    --inputs c,h,obs,enc_obs,tile_obs,none --models mlp --split-seed 0 --refits 1 \
    --queries-per-class 3 --query-dim 16 --mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 \
    --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2 --out-dir $O/A/${RUN}_${C6})

  # memory_probes takes no silent defaults either: record set, patch radius, query geometry and the whole MLP
  # schedule are required, and omitting them is what killed the first tiles-23 probe after 14 seconds.
  b=$(sbatch.tinyfat --parsable $P $dep --job-name=B_$tag scripts/cluster/mt2_probe_tinyfat.slurm \
    memory_probes --episodes-dir $EP --config-path $CONFIG --run-id $RUN --ckp $CKP --record-set sampled \
    --targets nearest_water,home_water,nearest_foliage,past_offset_8 \
    --inputs c,h,obs,enc_obs --patch-radius 3 --split-seed 0 --refits 1 --query-dim 16 \
    --mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 \
    --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2 --out-dir $O/B/${RUN}_${C6})

  for inp in c h; do
    r=$(sbatch.tinyfat --parsable $P $dep --job-name=C${inp}_$tag scripts/cluster/mt2_probe_tinyfat.slurm \
      linear_readout --episodes-dir $EP --config-path $CONFIG --run-id $RUN --ckp $CKP --input $inp \
      --split-seed 0 --extra-targets home_water \
      --out-csv $O/C/${RUN}_${C6}_readout_${inp}.csv --save-readout $O/C/${RUN}_${C6}_readout_${inp}.npz)
    echo "$RUN readout $inp ${r%%;*}"
  done
  echo "$RUN  A=${a%%;*}  B=${b%%;*}"
done
echo "seed $SEED: $ready conditions at $CKP updates, $skipped not yet there"
