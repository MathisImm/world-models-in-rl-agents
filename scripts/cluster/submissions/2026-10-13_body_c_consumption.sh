#!/bin/bash
# The held c ladder, thirst written into fed agents, again with drinking and eating logged per follow step
# (water_gain_k, food_gain_k; intervene.py from 18c7091), B seeds 1-5 at 2,000 (Woody, 4 CPUs; 13 October; results tree
# III.5.c). Fig. 4b is to show thirst given to fed agents two ways, perceived (the observation patch, within its 8 patched
# steps) and stored (written into c), next to a blind write of the same size; the c ladders of 2026-10-06_body_held_B.sh
# (seed 1) and 2026-10-07_body_c_thirst_seeds.sh (seeds 2-5) logged only "drank within the 16 followed steps", where the
# observation patch is ceiling-limited. Same design, read-outs and collection seeds as those runs (seed 1: 2011; seeds
# 2-5: 2011 + 10 s), so the events are theirs and the 16-step columns can be checked against them.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
git merge-base --is-ancestor 18c7091 HEAD || { echo "ERROR: checkout lacks 18c7091 (per-step consumption)" >&2; exit 1; }
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RO=$W/seeds2000_509ef6e/readouts; IV=$W/interventions/body_c_consumption_$V
[[ ! -e $IV/submitted_jobs.txt ]] || { echo "ERROR: $IV already submitted" >&2; exit 1; }
mkdir -p "$IV"; : > "$IV/submitted_jobs.txt"
for s in 1 2 3 4 5; do
  B=mt2_s64_structds_tiles0064_s$s
  if (( s == 1 )); then seed=2011; else seed=$((2011 + 10 * s)); fi
  [[ -f $RO/${B}_readout_c.npz && -f $RO/${B}_readout_h.npz && -f $W/runs/$B/model_002000.pt ]] \
    || { echo "ERROR: read-outs or checkpoint missing for $B" >&2; exit 1; }
  out=$IV/${B}_002000_body_c_thirst.csv
  [[ ! -e $out ]] || { echo "ERROR: $out exists" >&2; exit 1; }
  j=$(sbatch --parsable --job-name=bcc_thirst_s$s scripts/cluster/mt2_intervene_tinyfat.slurm \
    --run-id $B --ckp 2000 --config-path configs/mt2/sweep64/$B.yaml --runs-dir $W/runs --debug --experiment body \
    --edit-target water_level --edit-state c --readout $RO/${B}_readout_c.npz --readout-h $RO/${B}_readout_h.npz \
    --eligibility nearest_water --body-sigmas 0,0.6,1.2,1.8,2.4 --hold-steps 16 --fade-hold shadow --follow-steps 16 \
    --episodes 4000 --intervene-prob 0.5 --body-direction -1 --needs fed --collection-seed $seed --out-csv "$out")
  echo "bcc_thirst_s$s ${j%;*} woody" >> "$IV/submitted_jobs.txt"
done
echo "submitted $(wc -l < "$IV/submitted_jobs.txt") jobs on Woody -> $IV"
