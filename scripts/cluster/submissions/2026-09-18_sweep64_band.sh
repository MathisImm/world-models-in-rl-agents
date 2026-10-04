#!/bin/bash
# The learnable band on map 64, as a ladder inside one family instead of a scatter across lineages.
#
# Two things forced this shape. First, tiles 23 was meant to be the middle of the band and is not: at 0.56 % density
# only 58.4 % of lives ever drink and the median life is 42, which is m96 sbig at 0.43 % (61.2 %, 44), not a midpoint
# between that and the dense rungs (95-98 % drinking, median life 89-124). The edge lies between 0.56 % and 1.54 %.
# Second, the density table so far mixes six pilot runs with one sweep run - different lineages and different training
# lengths - so it cannot be read as a curve however the rungs are spaced.
#
# The structured sweep family answers both. Tiles 23, 32 and 45 on seed 1 are all finished at 5,000 updates, giving
# 0.56 / 0.78 / 1.10 % at one map size, one generator and one checkpoint, with nothing still training. The
# unstructured family cannot: only its tiles 23 has reached 5,000, and 32 and 45 are queued on Alex at 2,437 and
# 4,091. Collecting those now would pin a checkpoint that stops being final as soon as those jobs run, so they wait.
#
# Collection follows the pilots' protocol exactly (600 episodes, 8 states per life, fixed ages 8-256, obs history 8,
# collection seed 7, map seed from the config), so the rungs are comparable with each other and with tiles 23.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
ROOT=$W/sweep64
O=$ROOT/readouts_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"
CKP=5000
C6=$(printf %06d $CKP)

for TILES in 0023 0032 0045; do
  RUN=mt2_s64_structds_tiles${TILES}_s1
  CONFIG=configs/mt2/sweep64/${RUN}.yaml
  EP=$ROOT/activations/episodes/${RUN}_${C6}/pool
  [[ -f $W/runs/$RUN/model_${C6}.pt ]] || { echo "ERROR: $RUN has no checkpoint $C6" >&2; exit 2; }
  [[ -f $CONFIG ]] || { echo "ERROR: no config $CONFIG" >&2; exit 2; }
  T=sd$TILES

  collect=$(sbatch.tinyfat --parsable $P --job-name=col_$T scripts/cluster/mt2_collect_tinyfat.slurm \
    $RUN $CKP $W/runs $CONFIG $ROOT 600 8 8,16,32,64,128,256 7 config 8)
  collect=${collect%%;*}
  echo "$RUN collect $collect"

  for inp in c h; do
    jid=$(sbatch.tinyfat --parsable $P --dependency=afterok:$collect --job-name=ro${inp}_$T \
      scripts/cluster/mt2_probe_tinyfat.slurm linear_readout --episodes-dir $EP --config-path $CONFIG \
      --run-id $RUN --ckp $CKP --input $inp --split-seed 0 --extra-targets home_water \
      --out-csv $O/${RUN}_${C6}_readout_${inp}.csv --save-readout $O/${RUN}_${C6}_readout_${inp}.npz)
    echo "$RUN readout $inp ${jid%%;*}"
  done

  # The Act 1 number for this rung. Flags match the tiles-23 probe that actually ran (1524955), not the first
  # submission of it, which died in 14 s because episode_probes takes no silent defaults for the MLP schedule or
  # the tile-query geometry. The reported quantity is the ratio of the state read-out to the best observation
  # baseline, not the difference in percentage points: chance is 3.03 % on a 64 map against 2.04 % on a 96 map, so
  # percentage points do not cross map sizes, and the one matched pair we have (unstructured, 1.54 % against
  # 1.63 %) agrees to 1 % under the ratio while differing by 28 % under the difference.
  probe=$(sbatch.tinyfat --parsable $P --dependency=afterok:$collect --job-name=probe_$T \
    scripts/cluster/mt2_probe_tinyfat.slurm \
    episode_probes --episodes-dir $EP --config-path $CONFIG --run-id $RUN --ckp $CKP --record-set sampled \
    --targets position,hp,food,water --inputs c,h,obs,enc_obs,tile_obs,none --models mlp --split-seed 0 \
    --refits 1 --queries-per-class 3 --query-dim 16 --mlp-batch-size 1024 --mlp-max-steps 20000 \
    --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2 \
    --out-dir $ROOT/probes/${RUN}_${C6})
  echo "$RUN probe ${probe%%;*}"
done
