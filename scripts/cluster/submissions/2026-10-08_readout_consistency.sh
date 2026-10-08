#!/bin/bash
# Do the interventions move the content Act 1 measures? (TinyFat, CPU; 8 October; results tree R.13.) The read-outs the
# interventions steered along (c alone, all sampled records) against the c-part of the Act 1 probe (c joined with an
# observation baseline, fixed ages), on the five B seeds at 2,000, ages 16 and 32 (readout_consistency.py).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
S5=$W/seeds2000_509ef6e; OUT=$W/readout_consistency_$V; mkdir -p $OUT
for s in 1 2 3 4 5; do
  B=mt2_s64_structds_tiles0064_s$s
  sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=rc_B$s --output=$OUT/${B}_002000.txt \
    scripts/cluster/mt2_analysis_tinyfat.slurm readout_consistency.py --episodes-dir $S5/activations/episodes/${B}_002000/pool \
    --readout $S5/readouts/${B}_readout_c.npz --config-path configs/mt2/sweep64/$B.yaml --fixed-age 16 --fixed-age 32
done
echo "outputs -> $OUT"
