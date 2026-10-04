#!/bin/bash
# The battery on the first sweep rung that is both on map 64 (the decided map size) and in the sparse-but-learnable
# band: mt2_s64_unstr_tiles0023_s1, 23 resource tiles on 64x64 = 0.56 % density, finished at 5,000 updates.
#
# Our pilots jump from 1.54 % (96 % of agents drink, median life 87-101) straight to 0.26-0.43 % (27-59 % drink,
# median life 35-44), so nothing sits in the middle. This rung is the middle, and the collection itself answers where
# the learnable edge is on map 64: drink rate and median life at 0.56 %.
#
# Collection follows the pilots' protocol exactly (600 episodes, 8 states per life, fixed ages 8-256, obs history 8,
# collection seed 7, map seed from the config), so the numbers are comparable with them.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUN=mt2_s64_unstr_tiles0023_s1
CKP=5000
C6=$(printf %06d $CKP)
CONFIG=configs/mt2/sweep64/${RUN}.yaml
ROOT=$W/sweep64
O=$ROOT/readouts_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"
EP=$ROOT/activations/episodes/${RUN}_${C6}/pool

# The collection (1524835) and both read-outs (1524836/7) completed on 2026-09-18; only the probe is resubmitted,
# with the flags the probe module actually requires - it takes no silent defaults for the MLP schedule or the
# tile-query geometry, and the first submission was written from the launcher's out-of-date usage example.
# The Act 1 number for this rung: the state's advantage over the observation baselines, same protocol as the pilots.
sbatch.tinyfat $P --job-name=probe_t23 scripts/cluster/mt2_probe_tinyfat.slurm \
  episode_probes --episodes-dir $EP --config-path $CONFIG --run-id $RUN --ckp $CKP --record-set sampled \
  --targets position,hp,food,water --inputs c,h,obs,enc_obs,tile_obs,none --models mlp --split-seed 0 \
  --refits 1 --queries-per-class 3 --query-dim 16 --mlp-batch-size 1024 --mlp-max-steps 20000 \
  --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2 \
  --out-dir $ROOT/probes/${RUN}_${C6}
