#!/bin/bash
# Two small reruns on the trained structured-64 agents at 2,000, five seeds (Woody, CPU; 12 October; results tree
# III.1.g, R.11). Run on the Woody frontend; the job scripts run there unchanged (Woody had 8 idle 4-core nodes).
#   1. Pre-return, thirst patched 12 and 4 steps before the turn, with drinking and eating logged per follow step
#      (water_gain_k, food_gain_k; intervene.py from 18c7091), so the dip below the unpatched run after the turn (Fig. 4a)
#      can be split into drinking earlier and leaving against leaving without drinking. Design, read-outs and
#      collection seeds as in 2026-10-05_trained_2000.sh (lead 12: 3000 + 100 s + 31) and
#      2026-10-08_prereturn_core_seeds.sh (lead 4: 7000 + 10 s + 1), so the events are those of Fig. 4a and the closer_k
#      columns can be checked against the old run.
#   2. Retention of the main water (home_water read-out, fitted with the others in 2026-10-05_peak_seeds_body.sh),
#      design as in 2026-10-05_retention_seeds.sh, so Fig. 4c can show the main water as Figs 2b and 4a/e do.
# DRY=1 prints the commands instead of submitting.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
[[ -n "${DRY:-}" ]] || git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V" >&2
git merge-base --is-ancestor 18c7091 HEAD || { echo "ERROR: checkout lacks 18c7091 (per-step consumption)" >&2; exit 1; }
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; S5=$W/seeds2000_509ef6e; PY="${MT2_VENV:?set MT2_VENV to the mt2 venv}/bin/python"   # numpy for the read-out check
IV=$W/interventions/prereturn_consumption_$V; RT=$W/retention_home_$V
[[ -n "${DRY:-}" || ! -e $IV/submitted_jobs.txt ]] || { echo "ERROR: $IV already submitted" >&2; exit 1; }
mkdir -p $IV $RT
JOBS=$IV/submitted_jobs.txt; [[ -n "${DRY:-}" ]] || : > $JOBS
sub() {   # name [sbatch options] script args...
  local name=$1; shift
  if [[ -n "${DRY:-}" ]]; then echo "[$name] $*" >&2; return; fi
  local j; j=$(sbatch --parsable --job-name=$name "$@"); echo "$name ${j%;*} woody" >> $JOBS
}
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml; ro=$S5/readouts/${run}_readout_c.npz
  ep=$S5/activations/episodes/${run}_002000/pool
  [[ -f $RUNS/$run/model_002000.pt && -f $cfg && -f $ro && -d $ep ]] \
    || { echo "ERROR: checkpoint, config, read-out or pool missing for $run" >&2; exit 1; }
  "$PY" -c "import numpy as np, sys; assert 'home_water_weights' in np.load(sys.argv[1]).files" $ro \
    || { echo "ERROR: no home_water read-out in $ro" >&2; exit 1; }
  for spec in "water_thirst_lead12 12 $((3000 + 100 * s + 31))" "water_thirst_lead4 4 $((7000 + 10 * s + 1))"; do
    read -r name lead seed <<< "$spec"
    out=$IV/${run}_002000_$name.csv
    [[ ! -e $out ]] || { echo "ERROR: $out exists" >&2; exit 1; }
    sub pc_B${s}_$name scripts/cluster/mt2_intervene_tinyfat.slurm --experiment obs_patch --patch-steps 16 \
      --patch-value 10 --edit-target water_offset --eligibility pre_return --lead-steps $lead --replay \
      --collection-seed $seed --run-id $run --ckp 2000 --config-path $cfg --runs-dir $RUNS --debug --readout $ro \
      --follow-steps 24 --needs thirsty,hungry,fed --episodes 8000 --intervene-prob 0.9 --out-csv $out
  done
  # the analysis job asks for 8 CPUs; Woody's nodes have 4
  sub rh_B$s --cpus-per-task=4 scripts/cluster/mt2_analysis_tinyfat.slurm retention_replay.py --episodes-dir $ep \
    --checkpoint $RUNS/$run/model_002000.pt --readout $ro --targets home_water --fixed-age 16 --horizons 1,4,8,16 \
    --out-csv $RT/${run}_002000_age16_home_water.csv
done
[[ -n "${DRY:-}" ]] || echo "submitted $(wc -l < $JOBS) jobs on Woody (list: $JOBS): pre-return $IV, retention $RT" >&2
