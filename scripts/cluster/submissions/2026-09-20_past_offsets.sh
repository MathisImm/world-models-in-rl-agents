#!/bin/bash
# How far back does the state hold the agent's own path?
#
# past_offset_k is the displacement from the current cell to where the agent stood k steps ago. Sweeping
# k = 1, 2, 4, 8, 16, 32 gives the memory's decay curve directly, on the one quantity the agent unambiguously
# has access to - its own movement - rather than on a remembered resource whose identity is confounded.
#
# Two design points.
#
# FIXED AGE, not an age band. The collections keep record sets at exactly ages 8/16/32/64/128/256, so every k is
# measured on agents of *identical* age. With a band, past_offset_32 would be fitted on older agents than
# past_offset_4 (a 12-step-old agent has no 32-step history) and the decay curve would be confounded with age.
# Ages 32, 64 and 128 are run separately, which also shows whether the curve itself shifts as agents get older.
#
# FRAME BUFFERS AS THE BASELINE. obs_hist2/4/8 are the last k observations - the same information the agent
# recently had. The policy observation carries no absolute position, so a buffer cannot read off a displacement
# directly, but successive tile views constrain it. If c cannot beat the buffer at k = 4 and 8 then there is no
# path memory beyond the frames. path32 is deliberately excluded: it *is* the answer.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
P="--partition=work,broadwell256,long256"
OUT=$W/past_offsets_$V

TARGETS=past_offset_1,past_offset_2,past_offset_4,past_offset_8,past_offset_16,past_offset_32
INPUTS=c,h,obs,enc_obs,tile_obs,obs_hist2,obs_hist4,obs_hist8,none
common="--targets $TARGETS --inputs $INPUTS --patch-radius 3 --split-seed 0 --refits 3 --query-dim 16 \
        --mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 \
        --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"

RUNGS="
u256:mt2_s64_unstr_tiles0256_s1:5000:sweep64:sweep64
m96s150:pilot_m96_struct_tiles0150_s1:2725:probe_pilots:pilot
m64s63:pilot_m64_struct_tiles0063_s1:3235:probe_pilots:pilot
sbig:pilot_m96_sbig_long_s1:3396:probe_pilots:pilot
"
n=0
for spec in $RUNGS; do
  tag=$(echo $spec|cut -d: -f1); run=$(echo $spec|cut -d: -f2); ckp=$(echo $spec|cut -d: -f3)
  root=$(echo $spec|cut -d: -f4); cfgdir=$(echo $spec|cut -d: -f5); c6=$(printf %06d $ckp)
  ep=$W/$root/activations/episodes/${run}_${c6}/pool; cfg=configs/mt2/$cfgdir/${run}.yaml
  [[ -d $ep && -f $cfg ]] || { echo "ERROR: missing pool or config for $tag" >&2; exit 2; }
  # age 32 is the youngest at which past_offset_32 exists at all; 128 needs agents that live that long
  for age in 32 64 128; do
    sbatch.tinyfat $P --job-name=P${age}_$tag scripts/cluster/mt2_probe_tinyfat.slurm memory_probes \
      --episodes-dir $ep --config-path $cfg --run-id $run --ckp $ckp \
      --record-set fixed --fixed-age $age $common --out-dir $OUT/age_${age}/${run}_${c6} >/dev/null
    n=$((n+1))
  done
done
echo "submitted $n jobs to $OUT"
