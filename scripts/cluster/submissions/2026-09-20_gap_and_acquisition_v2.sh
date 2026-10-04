#!/bin/bash
# The density gap and the acquisition ladder, restarted after two false starts.
#
# What went wrong, so it is not repeated. The first attempt was cancelled mid-flight to move to maps drawn without
# replacement; that change was then reverted, because _map_id does not *choose* the map - it reproduces the choice
# NMMO makes from the env seed, and _check_map verifies the two agree. Collections are back on the original draw,
# which touches about 1,800 of the 4,000 maps per 2,400-episode pool. The second attempt died on an argparse error:
# episode_probes requires --queries-per-class and --query-dim unconditionally, even with no tile target.
#
# 1. THE GAP. tiles 64 (1.56 %) and tiles 128 (3.12 %), both finished at 5,000 and never collected. They close a 4x
#    span between the flat stretch (0.56-1.63 %) and the drop at 6.25 %, which is the only part of the ladder where
#    anything happens. Same root and the same 2,400 episodes as the rungs they are read against.
#
# 2. RATE OF ACQUISITION. The sparse and dense extremes at 250, 500, 1,000, 2,000 and 5,000 updates. A flat
#    converged ladder does not say density leaves no mark; it may set how fast the advantage appears.
#
#    These go to their own root with 1,200 episodes at *every* checkpoint including 5,000, rather than reusing the
#    2,400-episode pools already under sweep64. Reusing them would make the last point of the curve the only one
#    drawn from twice as many episodes, and the cap matches records, not maps.
#
#    Only the 8-16 age band: early agents die young, so age composition shifts with training and a pooled probe
#    would read that shift as a change in the representation.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
P="--partition=work,broadwell256,long256"
AGES=8,16,32,64,128,256

common="--record-set sampled --targets position --inputs c,h,obs,enc_obs,tile_obs,none,c+obs,c_shuffled+obs \
        --models mlp --queries-per-class 3 --query-dim 16 --split-seed 0 --refits 3 --mlp-batch-size 1024 \
        --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"

# ---- 1. the gap rungs, into the ladder's own root ------------------------------------------------------------
GAP=$W/age_gap_$V
for tiles in 0064 0128; do
  run=mt2_s64_unstr_tiles${tiles}_s1; ckp=5000; c6=005000
  cfg=configs/mt2/sweep64/${run}.yaml
  [[ -f $cfg ]] || { echo "ERROR: no config $cfg" >&2; exit 2; }
  [[ -f $W/runs/$run/model_${c6}.pt ]] || { echo "ERROR: $run has no $c6" >&2; exit 2; }
  [[ -d $W/sweep64/activations/episodes/${run}_${c6} ]] && { echo "ERROR: pool for $run already exists" >&2; exit 2; }
  col=$(sbatch.tinyfat --parsable $P --job-name=gap_$tiles scripts/cluster/mt2_collect_tinyfat.slurm \
        $run $ckp $W/runs $cfg $W/sweep64 2400 8 $AGES 7 config 8); col=${col%%;*}
  echo "  gap $run collect $col"
  for bc in 8:16:500 16:32:1000; do
    band=$(echo $bc|cut -d: -f1,2); cap=$(echo $bc|cut -d: -f3)
    sbatch.tinyfat $P --dependency=afterok:$col --job-name=Gp${band%%:*}_$tiles \
      scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
      --episodes-dir $W/sweep64/activations/episodes/${run}_${c6}/pool --config-path $cfg \
      --run-id $run --ckp $ckp $common --age-band $band --cap-per-split $cap \
      --out-dir $GAP/band_${band/:/_}/${run}_${c6} >/dev/null
  done
done

# ---- 2. the acquisition ladder, in a root of its own ----------------------------------------------------------
ROOT=$W/acq_pools; OUT=$W/acquisition_$V
for run in mt2_s64_structds_tiles0023_s1 mt2_s64_unstr_tiles0256_s1; do
  cfg=configs/mt2/sweep64/${run}.yaml
  for ckp in 250 500 1000 2000 5000; do
    c6=$(printf %06d $ckp)
    [[ -f $W/runs/$run/model_${c6}.pt ]] || { echo "ERROR: $run has no $c6" >&2; exit 2; }
    col=$(sbatch.tinyfat --parsable $P --job-name=acq_${ckp} scripts/cluster/mt2_collect_tinyfat.slurm \
          $run $ckp $W/runs $cfg $ROOT 1200 8 $AGES 7 config 8); col=${col%%;*}
    echo "  acq $run @$ckp collect $col"
    sbatch.tinyfat $P --dependency=afterok:$col --job-name=Aq_${ckp} \
      scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
      --episodes-dir $ROOT/activations/episodes/${run}_${c6}/pool --config-path $cfg \
      --run-id $run --ckp $ckp $common --age-band 8:16 --cap-per-split 400 \
      --out-dir $OUT/ckp_${c6}/${run} >/dev/null
  done
done
echo "submitted: 2 gap rungs (4 probes) and 10 acquisition points"
