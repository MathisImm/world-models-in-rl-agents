#!/bin/bash
# Three things the age-matched result asked for.
#
# 1. RECENCY. The state's advantage over the observation falls with the agent's age on every rung, from about 2.1
#    at ages 8-15 to 0.8 past 128. One reading is that the memory degrades; another is that agents only hold recent
#    experience, so an older agent's *sightings* are older and it is recency, not age, that decays. Those separate
#    in the data, and memory_probes already reports the nearest targets in recency strata (1-8, 9-32, 33+ steps
#    since the cell was last in view) - the walk-back check already found the state beats an 8-frame buffer mainly
#    at 9-32. Runs on the existing collections; no waiting.
#
# 2. MORE SAMPLES. The age-matched ladder cannot be doubled from the present collections: to reach a cap of 1000 in
#    the youngest band only the three rungs with enough records survive, and all three are sparse, so the density
#    contrast disappears. Dense rungs are short of *young* records and sparse rungs short of *old* ones - a
#    structural limit, not a bad cap. 2,400 episodes instead of 600 quadruples every band.
#
# 3. THREE REFITS. The 32-63 column spreads from 0.77 to 1.18 across rungs, which may be fitting noise rather than
#    sampling noise. Averaging three refits separates them: if the spread shrinks it was the fit.
#
# Collections go to a new root, because the collector refuses to add episodes to a directory that already holds
# them. About 4.4 GB a rung, 31 GB in total; Woody is at 407 GB of 1000.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
P="--partition=work,broadwell256,long256"
OLD=$W/probe_pilots
NEW=$W/probe_pilots_2400
mkdir -p $NEW

PILOTS="m96unstr24:pilot_m96_unstr_tiles0024_s1:3816 m96sbig:pilot_m96_sbig_long_s1:3396 \
        m64struct63:pilot_m64_struct_tiles0063_s1:3235 m64unstr63:pilot_m64_unstr_tiles0063_s1:2207 \
        m96struct150:pilot_m96_struct_tiles0150_s1:2725 m96unstr150:pilot_m96_unstr_tiles0150_s1:1009"

# ---- 1. recency, on what we already have -------------------------------------------------------------------
for spec in $PILOTS; do
  tag=$(echo $spec | cut -d: -f1); run=$(echo $spec | cut -d: -f2); ckp=$(echo $spec | cut -d: -f3)
  c6=$(printf %06d $ckp); ep=$OLD/activations/episodes/${run}_${c6}/pool
  [[ -d $ep ]] || { echo "skip $tag"; continue; }
  sbatch.tinyfat $P --job-name=rec_$tag scripts/cluster/mt2_probe_tinyfat.slurm \
    memory_probes --episodes-dir $ep --config-path configs/mt2/pilot/${run}.yaml --run-id $run --ckp $ckp \
    --record-set sampled --targets nearest_water,nearest_foliage --inputs c,h,obs,enc_obs \
    --patch-radius 3 --split-seed 0 --refits 3 --query-dim 16 --mlp-batch-size 1024 --mlp-max-steps 20000 \
    --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2 \
    --out-dir $W/recency_$V/${run}_${c6}
done

# ---- 2 and 3. bigger collections, then the age bands again at four times the cap and three refits -----------
common="--record-set sampled --targets position --inputs c,h,obs,enc_obs,tile_obs,none --models mlp \
        --split-seed 0 --refits 3 --queries-per-class 3 --query-dim 16 --mlp-batch-size 1024 \
        --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"
for spec in $PILOTS; do
  tag=$(echo $spec | cut -d: -f1); run=$(echo $spec | cut -d: -f2); ckp=$(echo $spec | cut -d: -f3)
  c6=$(printf %06d $ckp); cfg=configs/mt2/pilot/${run}.yaml
  col=$(sbatch.tinyfat --parsable $P --job-name=col24_$tag scripts/cluster/mt2_collect_tinyfat.slurm \
    $run $ckp $W/runs $cfg $NEW 2400 8 8,16,32,64,128,256 7 config 8)
  col=${col%%;*}; echo "$run collect24 $col"
  ep=$NEW/activations/episodes/${run}_${c6}/pool
  for bc in 8:16:2000 16:32:4000 32:64:4000; do
    band=$(echo $bc | cut -d: -f1,2); cap=$(echo $bc | cut -d: -f3)
    sbatch.tinyfat $P --dependency=afterok:$col --job-name=A${band%%:*}_$tag \
      scripts/cluster/mt2_probe_tinyfat.slurm episode_probes --episodes-dir $ep --config-path $cfg \
      --run-id $run --ckp $ckp $common --age-band $band --cap-per-split $cap \
      --out-dir $W/age_matched24_$V/band_${band/:/_}/${run}_${c6} >/dev/null
  done
done
echo "submitted: recency on the existing pools, and 2,400-episode collections chained to the age bands"
