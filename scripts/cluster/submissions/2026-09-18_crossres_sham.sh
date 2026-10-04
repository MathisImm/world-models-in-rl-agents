#!/bin/bash
# Cross-resource, third attempt: with a sham arm and with the edit held.
#
# The first run was void (the foliage edit installed a water level). The second ran correctly but could not answer
# the question: the edits were single writes, so with a per-step gain of 0.33-0.75 the installed value was gone
# within a few steps of a 16-step window - and worse, the reference arm was a control perturbation. Even a
# rank-matched placebo drawn in the read-out's complement drives agents away from their own remembered cell from
# the first step (cosine -0.40 on Structured Big against +0.46 for the treated arm), so treated - placebo measured
# the difference between an on-axis edit and an off-axis one at every step, k = 1 included.
#
# This run holds the value at all 16 follow steps and carries the sham arm: the agent's own true offset re-installed
# by the same machinery, so treated - sham holds the writing fixed and changes only the information.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
O=$W/interventions/crossres_sham_$V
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
          --min-distance 4 --intervene-prob 0.3 --hold-steps 16 --sham-hold \
          --readout $W/$where/${run}_${c6}_readout_c.npz"
  for pair in water:nearest_water:771 foliage:nearest_foliage:772; do
    res=${pair%%:*}; elig=$(echo $pair | cut -d: -f2); seed=${pair##*:}
    sbatch.tinyfat $P --job-name=xr3_${res}_$tag scripts/cluster/mt2_intervene_tinyfat.slurm --experiment edit \
      --edit-target ${res}_offset --eligibility $elig --collection-seed $seed $common \
      --out-csv $O/${run}_xres_${res}.csv
  done
done
