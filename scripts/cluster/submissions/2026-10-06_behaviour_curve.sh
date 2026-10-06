#!/bin/bash
# Behaviour along training on B, seeds 1-3 (TinyFat, CPU; 6 October; results tree I.5.e). The excursion analysis of
# "Returns on B" (behaviour --design excursions) on every training-length pool: when trips to water become returns to
# the main water, how long and efficient they are, how much they retrace. It answers whether early agents make returns
# at all - the confound of the pre-return patch over training (L2.5.b) - and describes what changes while the memory
# falls. Read with behaviour_curve.py.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
OUT=$W/behaviour_curve_$V; mkdir -p $OUT
n=0
for spec in "1 trainlen_B_dba2c7b" "2 trainlen_B_s2_71652ec" "3 trainlen_B_s3_71652ec"; do
  read -r s dir <<< "$spec"
  run=mt2_s64_structds_tiles0064_s$s
  for ep in $W/$dir/activations/episodes/${run}_*/pool; do
    ckp=$(basename $(dirname $ep)); ckp=$((10#${ckp##*_}))
    "${SB[@]}" --job-name=bc_s${s}_$ckp scripts/cluster/mt2_probe_tinyfat.slurm behaviour --episodes-dir $ep \
      --run-id $run --ckp $ckp --design excursions --min-distance 4 --margin 2 --choice-every 2 --horizon 8 \
      --low-level 40 --high-level 70 --seed 0 --out-csv $OUT/${run}_$(printf %06d $ckp)_excursions.csv >/dev/null
    n=$((n+1))
  done
done
echo "submitted $n jobs -> $OUT"
