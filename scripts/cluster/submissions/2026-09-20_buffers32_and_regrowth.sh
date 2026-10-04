#!/bin/bash
# Two collections that need making, for two different reasons.
#
# 1. A REAL BUFFER CEILING. Every collection so far kept obs_history 8, and FRAME_STACKS was (2, 4, 8). So the
#    place where the state overtakes the frame buffer - k = 8 - is exactly the only horizon ever stored, and could
#    not be told apart from the storage limit. With 32 frames kept, obs_hist16 and obs_hist32 become fittable and
#    the buffer can be read as what it should be: a ceiling on what the recent frames alone can supply, not a
#    rival that conveniently runs out.
#
# 2. THE REGROWTH AXIS, WHICH HAS NEVER BEEN PROBED. Eight runs - structured and unstructured x four foliage
#    regrowth rates - are trained to 5,000 updates and have zero episode pools. Regrowth is a *temporal* axis
#    orthogonal to density and structure, and unlike either it makes a differential prediction that is hard to
#    explain away as a metric artefact: if food comes back, remembering where it was is worth more, so foliage
#    memory should strengthen with regrowth rate while water memory stays flat. A within-run specificity control
#    of that kind is exactly what the density ladder never had.
#
# Everything is collected with --obs-history 32 so the buffer question never has to be asked twice.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
P="--partition=work,broadwell256,long256"
ROOT=$W/hist32
AGES=8,16,32,64,128,256

# ---- 1. the three pilots the past-offset curve was measured on, recollected with 32 frames -------------------
for spec in u256:mt2_s64_unstr_tiles0256_s1:5000:sweep64 \
            m96s150:pilot_m96_struct_tiles0150_s1:2725:pilot \
            sbig:pilot_m96_sbig_long_s1:3396:pilot; do
  tag=${spec%%:*}; r=${spec#*:}; run=${r%%:*}; r=${r#*:}; ckp=${r%%:*}; cfgdir=${r#*:}
  cfg=configs/mt2/$cfgdir/${run}.yaml
  [[ -f $cfg ]] || { echo "ERROR: no config $cfg" >&2; exit 2; }
  sbatch.tinyfat $P --job-name=h32_$tag scripts/cluster/mt2_collect_tinyfat.slurm \
    $run $ckp $W/runs $cfg $ROOT 1200 8 $AGES 7 config 32
done

# ---- 2. the regrowth ladder, both generators ------------------------------------------------------------------
for gen in structds unstr; do
  for rate in 0125 0250 0500 2000; do
    run=mt2_s64_${gen}_regrow${rate}_s1
    cfg=configs/mt2/sweep64/${run}.yaml
    [[ -f $cfg ]] || { echo "ERROR: no config $cfg" >&2; exit 2; }
    [[ -f $W/runs/$run/model_005000.pt ]] || { echo "ERROR: $run has no 5000 checkpoint" >&2; exit 2; }
    sbatch.tinyfat $P --job-name=rg_${gen}${rate} scripts/cluster/mt2_collect_tinyfat.slurm \
      $run 5000 $W/runs $cfg $ROOT 1200 8 $AGES 7 config 32
  done
done
echo "submitted 11 collections to $ROOT (probes follow once these land)"
