#!/bin/bash
# Reruns of the cross-resource edits after two bugs the sparse runs exposed: --edit-target foliage_offset installed
# the water_level value (90, 90) instead of a rotation, and the placebo was a random direction in all 64 dimensions
# where the treatment is a value inside two - on Structured Big the placebo drove agents away from their own
# remembered water (-0.75 of a cosine) while the treated rotation left them approaching it (+0.22).
# Both are fixed; the interchange runs are unaffected and keep running.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
scancel -M tinyfat --name=xr_water_m64_struct_tiles0063 --name=xr_foliage_m64_struct_tiles0063 \
                   --name=xr_water_m96_struct_tiles0150 --name=xr_foliage_m96_struct_tiles0150 \
                   --name=sp_xr_water_m96_sbig_long 2>/dev/null || true
O=$W/interventions/crossres_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"
for spec in pilot_m96_sbig_long_s1:3396:dynamics/dynamics_b63b964 \
            pilot_m96_unstr_tiles0024_s1:3816:dynamics/dynamics_b63b964 \
            pilot_m64_struct_tiles0063_s1:3235:interventions/targeted_0fe1be3 \
            pilot_m96_struct_tiles0150_s1:2725:interventions/targeted_0fe1be3; do
  run=$(echo $spec | cut -d: -f1); ckp=$(echo $spec | cut -d: -f2); where=$(echo $spec | cut -d: -f3)
  c6=$(printf %06d $ckp); tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  common="--run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs --debug \
          --rotation 180 --edit-state c --needs thirsty,hungry,fed --episodes 3000 --follow-steps 16 \
          --min-distance 4 --intervene-prob 0.3 --readout $W/$where/${run}_${c6}_readout_c.npz"
  for pair in water:nearest_water:751 foliage:nearest_foliage:752; do
    res=${pair%%:*}; elig=$(echo $pair | cut -d: -f2); seed=${pair##*:}
    sbatch.tinyfat $P --job-name=xr2_${res}_$tag scripts/cluster/mt2_intervene_tinyfat.slurm --experiment edit \
      --edit-target ${res}_offset --eligibility $elig --collection-seed $seed $common \
      --out-csv $O/${run}_xres_${res}.csv
  done
done
