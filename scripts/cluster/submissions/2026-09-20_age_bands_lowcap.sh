#!/bin/bash
# The density ladder refitted at a cap the dense rung can meet.
#
# The 6.25 % rung (unstr_tiles0256) is the one the whole density question turns on - it was the only rung whose
# pooled ratio fell below 1.0, which is what made a step rather than a gradient plausible. Its 2,400-episode
# collection succeeded, but all three age-band probes refused: dense maps make long lives, so the rung holds only
# 576 / 1,064 / 1,653 validation records in the three bands against caps of 2,000 / 4,000 / 4,000. Refusing was
# right - an unequal cap is not a matched comparison, since the number of training samples sets the accuracy.
#
# So every rung is refitted at a cap the dense rung can meet: 500 / 1000 / 1600. This buys the high-density point
# at the price of precision on the rungs that already had four times the data, which is why the 2,000/4,000 fits
# are kept rather than replaced - the two are read together, one for resolution and one for reach.
#
# 11 rungs x 3 bands = 33 jobs, each small.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
P="--partition=work,broadwell256,long256"
OUT=$W/age_lowcap_$V

common="--record-set sampled --targets position --inputs c,h,obs,enc_obs,tile_obs,none --models mlp \
        --split-seed 0 --refits 3 --queries-per-class 3 --query-dim 16 --mlp-batch-size 1024 \
        --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"

# tag:run:ckp:root:configdir - the sweep rungs and the pilots live under different roots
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
  root=$(echo $spec|cut -d: -f4); cfgdir=$(echo $spec|cut -d: -f5)
  c6=$(printf %06d $ckp)
  ep=$W/$root/activations/episodes/${run}_${c6}/pool
  cfg=configs/mt2/$cfgdir/${run}.yaml
  [[ -d $ep ]] || { echo "ERROR: no pool $ep" >&2; exit 2; }
  [[ -f $cfg ]] || { echo "ERROR: no config $cfg" >&2; exit 2; }
  eps=$(ls $ep/episode_*.pt 2>/dev/null | wc -l)
  [[ $eps -ge 2400 ]] || { echo "ERROR: $tag has $eps episodes, expected 2400" >&2; exit 2; }
  echo "$tag: $eps episodes"
  for bc in 8:16:500 16:32:1000 32:64:1600; do
    band=$(echo $bc|cut -d: -f1,2); cap=$(echo $bc|cut -d: -f3)
    sbatch.tinyfat $P --job-name=L${band%%:*}_$tag scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
      --episodes-dir $ep --config-path $cfg --run-id $run --ckp $ckp $common \
      --age-band $band --cap-per-split $cap --out-dir $OUT/band_${band/:/_}/${run}_${c6} >/dev/null
    n=$((n+1))
  done
done
echo "submitted $n jobs to $OUT"
