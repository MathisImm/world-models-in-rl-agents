#!/bin/bash
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
git rev-parse --short HEAD
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
P="--partition=work,broadwell256,long256 --cpus-per-task=24"
mkdir -p $W/probe_pilots/behaviour_excursions
for rc in pilot_m64_struct_tiles0063_s1:3235 pilot_m64_struct_tiles0063_s1:2200 pilot_m96_struct_tiles0150_s1:2725 pilot_m96_struct_tiles0150_s1:1000 pilot_m64_struct_tiles0016_s1:4100 pilot_m96_struct_tiles0024_s1:3738 pilot_m64_unstr_tiles0063_s1:2207 pilot_m96_unstr_tiles0150_s1:1009 pilot_m64_unstr_tiles0016_s1:4100 pilot_m96_unstr_tiles0024_s1:3816 pilot_m96_sbig_long_s1:3396; do
  run=${rc%%:*}; ckp=${rc##*:}; c6=$(printf %06d $ckp)
  tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  sbatch.tinyfat $P --job-name=exc_${tag}_${ckp} scripts/cluster/mt2_probe_tinyfat.slurm behaviour \
    --episodes-dir $W/probe_pilots/activations/episodes/${run}_${c6}/pool --run-id $run --ckp $ckp --design excursions \
    --min-distance 4 --margin 2 --choice-every 2 --horizon 8 --low-level 40 --high-level 70 --seed 0 \
    --out-csv $W/probe_pilots/behaviour_excursions/${run}_${c6}_excursions.csv
done
