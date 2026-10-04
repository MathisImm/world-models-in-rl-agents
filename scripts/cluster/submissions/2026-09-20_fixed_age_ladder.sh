#!/bin/bash
# The density ladder on the FIXED-age records, which is what it should always have used.
#
# The age bands filter the `sampled` record set, and that set is a reservoir of 8 states per life regardless of
# how long the life is. Each agent's contribution to a young band is therefore weighted by 8/lifespan, so short
# lives dominate. Measured on the dense rung: agents contributing to the sampled 8-16 band have a median lifespan
# of 115 steps, against 1,986 for the population alive at age 8 - a 17x survivorship bias, in the band we read the
# headline numbers off. On m96 structured it is 1.7x, on the sparse rungs about 1x.
#
# That is the confound the age-matched analysis was introduced to remove, reintroduced by the sampling scheme. It
# scales with lifespan, and the density ladder *is* a lifespan ladder (median life 43 at 2.11 %, 2,048 at 23.5 %),
# so the bias varies systematically along the axis being measured.
#
# The fixed record set has exactly one record per agent per age, so it reproduces the population alive at that age
# by construction: 3,000 records against the band's 384 on the dense rung, and no lifespan weighting at all.
#
# Ages 8, 16, 32, 64, 128. A rung that cannot fill the cap at an age fails loudly and is excluded there.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
P="--partition=work,broadwell256,long256"
OUT=$W/fixed_age_$V

INPUTS=c,h,obs,enc_obs,tile_obs,none,c+obs,c_shuffled+obs
common="--record-set fixed --targets position,spawn_position,spawn_offset --inputs $INPUTS --models mlp \
        --queries-per-class 3 --query-dim 16 --split-seed 0 --refits 3 --mlp-batch-size 1024 \
        --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"

RUNGS="
sd23:mt2_s64_structds_tiles0023_s1:5000:sweep64:sweep64
sd32:mt2_s64_structds_tiles0032_s1:5000:sweep64:sweep64
sd45:mt2_s64_structds_tiles0045_s1:5000:sweep64:sweep64
u23:mt2_s64_unstr_tiles0023_s1:5000:sweep64:sweep64
u256:mt2_s64_unstr_tiles0256_s1:5000:sweep64:sweep64
m64s63:pilot_m64_struct_tiles0063_s1:3235:probe_pilots:pilot
m64u63:pilot_m64_unstr_tiles0063_s1:2207:probe_pilots:pilot
m96s150:pilot_m96_struct_tiles0150_s1:2725:probe_pilots:pilot
m96u150:pilot_m96_unstr_tiles0150_s1:1009:probe_pilots:pilot
m96u24:pilot_m96_unstr_tiles0024_s1:3816:probe_pilots:pilot
sbig:pilot_m96_sbig_long_s1:3396:probe_pilots:pilot
"
n=0
for spec in $RUNGS; do
  tag=$(echo $spec|cut -d: -f1); run=$(echo $spec|cut -d: -f2); ckp=$(echo $spec|cut -d: -f3)
  root=$(echo $spec|cut -d: -f4); cfgdir=$(echo $spec|cut -d: -f5); c6=$(printf %06d $ckp)
  ep=$W/$root/activations/episodes/${run}_${c6}/pool; cfg=configs/mt2/$cfgdir/${run}.yaml
  [[ -d $ep && -f $cfg ]] || { echo "ERROR: missing pool or config for $tag" >&2; exit 2; }
  for age in 8 16 32 64 128; do
    sbatch.tinyfat $P --job-name=F${age}_$tag scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
      --episodes-dir $ep --config-path $cfg --run-id $run --ckp $ckp $common --fixed-age $age \
      --cap-per-split 400 --out-dir $OUT/age_${age}/${run}_${c6} >/dev/null
    n=$((n+1))
  done
done
echo "submitted $n jobs to $OUT"
