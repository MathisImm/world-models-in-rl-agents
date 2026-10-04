#!/bin/bash
# The rich end of the map-64 unstructured ladder, because the band turned out to be a plateau.
#
# The structured band rungs came back flat: 0.56 / 0.78 / 1.10 % give ratios 1.613 / 1.671 / 1.548, no gradient
# across a 2x density range. The age-matched control says the pooled pilot ladder is partly age composition too.
# What still stands is the sign-flip replication, which spans 20 to 160 tiles - an 8x range. So the gradient, if it
# is there, needs a wide span, and the sweep's own wide end is the thing to measure.
#
# tiles 128 (3.13 %) is the rung we actually want next and it is NOT ready: seed 1 sits at update 2,627 and the job
# is still pending on Alex, so pinning it now would fix a checkpoint that stops being final - the mistake tiles 45
# nearly walked into yesterday. tiles 256 is finished at 5,000 and pairs with tiles 23 (0.56 %, also 5,000, already
# probed) for an 11x span in one lineage at one checkpoint. Collect 128 when it reaches 5,000.
#
# Collection follows the pilots' protocol exactly, so this rung is comparable with tiles 23 and with the band.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUN=mt2_s64_unstr_tiles0256_s1
CKP=5000
C6=$(printf %06d $CKP)
CONFIG=configs/mt2/sweep64/${RUN}.yaml
ROOT=$W/sweep64
O=$ROOT/readouts_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"
EP=$ROOT/activations/episodes/${RUN}_${C6}/pool

[[ -f $W/runs/$RUN/model_${C6}.pt ]] || { echo "ERROR: $RUN has no checkpoint $C6" >&2; exit 2; }
[[ -f $CONFIG ]] || { echo "ERROR: no config $CONFIG" >&2; exit 2; }

collect=$(sbatch.tinyfat --parsable $P --job-name=col_u256 scripts/cluster/mt2_collect_tinyfat.slurm \
  $RUN $CKP $W/runs $CONFIG $ROOT 600 8 8,16,32,64,128,256 7 config 8)
collect=${collect%%;*}
echo "collect $collect"

for inp in c h; do
  jid=$(sbatch.tinyfat --parsable $P --dependency=afterok:$collect --job-name=ro${inp}_u256 \
    scripts/cluster/mt2_probe_tinyfat.slurm linear_readout --episodes-dir $EP --config-path $CONFIG \
    --run-id $RUN --ckp $CKP --input $inp --split-seed 0 --extra-targets home_water \
    --out-csv $O/${RUN}_${C6}_readout_${inp}.csv --save-readout $O/${RUN}_${C6}_readout_${inp}.npz)
  echo "readout $inp ${jid%%;*}"
done

probe=$(sbatch.tinyfat --parsable $P --dependency=afterok:$collect --job-name=probe_u256 \
  scripts/cluster/mt2_probe_tinyfat.slurm \
  episode_probes --episodes-dir $EP --config-path $CONFIG --run-id $RUN --ckp $CKP --record-set sampled \
  --targets position,hp,food,water --inputs c,h,obs,enc_obs,tile_obs,none --models mlp --split-seed 0 \
  --refits 1 --queries-per-class 3 --query-dim 16 --mlp-batch-size 1024 --mlp-max-steps 20000 \
  --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2 \
  --out-dir $ROOT/probes/${RUN}_${C6})
echo "probe ${probe%%;*}"
