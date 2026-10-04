#!/bin/bash
# Does the state add anything the current frame lacks? A ratio cannot answer this.
#
# The density ladder is read as state accuracy / best observation accuracy. Two things break that at the dense end.
# The state is downstream of the observation - the LSTM input *is* the encoded frame - so the ratio floors near 1.0
# by construction, and "no advantage" is its null expectation rather than a finding. And on the 6.25 % rung the
# frame itself is twice as informative (tile_obs 0.115 against 0.044-0.071 elsewhere) while the base rate doubles
# too, so the ratio is compressed from both ends.
#
# The incremental probe replaces it: fit on c+X against c_shuffled+X, where the shuffled state keeps the marginal
# statistics and destroys the correspondence. It costs the fit exactly what any 64 extra columns cost, so the
# difference is what c carries that X does not. That gives every rung a real zero.
#
# path32 is carried as a ceiling. It is the agent's own recent path, which is most of what determines position, so
# it bounds how much there is to know - without it, "c adds nothing" cannot be told apart from "there is nothing
# left to add", which is exactly the doubt the dense rung raises.
#
# Three targets, because "position" mixes two competences the ledger already separates: spawn_offset is path
# integration with no map anchor, spawn_position is the anchor alone.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
P="--partition=work,broadwell256,long256"
OUT=$W/incremental_$V

INPUTS=c,obs,tile_obs,none,path32,c+obs,c_shuffled+obs,c+tile_obs,c_shuffled+tile_obs,c+path32,c_shuffled+path32
common="--record-set sampled --targets position,spawn_offset,spawn_position --inputs $INPUTS --models mlp --queries-per-class 3 --query-dim 16 \
        --split-seed 0 --refits 3 --mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 \
        --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"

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
  [[ -d $ep ]] || { echo "ERROR: no pool $ep" >&2; exit 2; }
  [[ -f $cfg ]] || { echo "ERROR: no config $cfg" >&2; exit 2; }
  for bc in 8:16:500 16:32:1000; do
    band=$(echo $bc|cut -d: -f1,2); cap=$(echo $bc|cut -d: -f3)
    sbatch.tinyfat $P --job-name=I${band%%:*}_$tag scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
      --episodes-dir $ep --config-path $cfg --run-id $run --ckp $ckp $common \
      --age-band $band --cap-per-split $cap --out-dir $OUT/band_${band/:/_}/${run}_${c6} >/dev/null
    n=$((n+1))
  done
done
echo "submitted $n jobs to $OUT"
