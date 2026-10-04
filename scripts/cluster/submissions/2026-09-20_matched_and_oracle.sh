#!/bin/bash
# Two things the first incremental run could not settle.
#
# 1. A DIMENSION-MATCHED BASELINE. c+obs pairs 64 state dimensions with ~1,000 observation ones. The tile_obs
#    control showed the gain is not driven by input width - a 9-dimensional baseline gives the same 0.057 - but
#    enc_obs is the better comparison for a different reason: it *is* the LSTM input, so it has exactly c's width
#    by construction, and it is the network's own summary of the frame rather than raw values a probe must
#    re-learn. c+enc_obs asks whether the recurrence adds anything to what the encoder already handed it.
#
# 2. AN ORACLE CEILING. path32_spawn is the agent's whole recent path plus its origin. Displacements are relative,
#    so the path alone fixes position only up to an unknown start; adding the spawn determines the current cell
#    exactly. At ages 8-16 path32 already spans the entire life, so this is everything the agent could possibly
#    know about where it is. Two readings, both useful: if the probe reaches near-ceiling on it, the headroom
#    argument is proven and c's 0.09-0.12 is far below what is available; if the probe cannot integrate even with
#    perfect information, then the probe is the limit and every position number in the programme is a lower bound.
#    It is flagged input_contains_target, because it is a positive control and not a baseline.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
P="--partition=work,broadwell256,long256"
OUT=$W/matched_$V

INPUTS=c,enc_obs,path32,path32_spawn,none,c+enc_obs,c_shuffled+enc_obs,c+path32_spawn,c_shuffled+path32_spawn
common="--record-set sampled --targets position,spawn_position --inputs $INPUTS --models mlp \
        --queries-per-class 3 --query-dim 16 --split-seed 0 --refits 3 --mlp-batch-size 1024 \
        --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"

RUNGS="
sd23:mt2_s64_structds_tiles0023_s1:5000:sweep64:sweep64
u23:mt2_s64_unstr_tiles0023_s1:5000:sweep64:sweep64
u256:mt2_s64_unstr_tiles0256_s1:5000:sweep64:sweep64
m64s63:pilot_m64_struct_tiles0063_s1:3235:probe_pilots:pilot
m96s150:pilot_m96_struct_tiles0150_s1:2725:probe_pilots:pilot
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
    sbatch.tinyfat $P --job-name=M${band%%:*}_$tag scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
      --episodes-dir $ep --config-path $cfg --run-id $run --ckp $ckp $common \
      --age-band $band --cap-per-split $cap --out-dir $OUT/band_${band/:/_}/${run}_${c6} >/dev/null
    n=$((n+1))
  done
done
echo "submitted $n jobs to $OUT"
