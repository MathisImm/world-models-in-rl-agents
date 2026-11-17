#!/bin/bash
# The main-water fade at the turn home (Woody, CPU; 20 October; results tree II.2.h). Fig. 3c fades the remembered
# offset to the main water on trips already approaching it (--eligibility home_trip, 4-8 tiles, --require-approach),
# where intact agents take their first drink there in 70-88 % (thirsty) of events: near the ceiling, and the agents are
# already on their way. This fades the same offset (home_water read-out, --edit-target home_offset) at the moment of
# Fig. 4's patch, 12 steps before the agent turns back toward its main water in its natural run (--eligibility
# pre_return --lead-steps 12 --replay: the natural pass of each episode finds the turn, the replayed pass intervenes).
# Same fade otherwise (shadow hold of 16 steps, which spans the turn; alpha ladder, blind and scramble arms), followed
# for 32 steps, since at the apex the agent is often more than 8 tiles out. The needs are the agents' own (thirsty,
# hungry, fed; at the turn most are hungry), so with seven arms 8,000 episodes give only ~25-70 thirsty events per arm
# and seed (Fig. 4b's run, prereturn_consumption_2b49264): 16 shards x 4,000 episodes per seed, collection seeds
# 9000 + 100 s + k (k = 1-16; the family is unused), each shard with a continuation job for the 24 h limit (as
# 2026-10-15_prereturn_consumption_satiety.sh). Decided before reading it (Mathis, 20 Oct): if the fade shows at the
# turn and the intact agents are off the ceiling, it becomes Fig. 3c and the current design moves to the supplement;
# otherwise Fig. 3c stays. Both are reported either way.
#
#   SMOKE=1 2026-10-20_prereturn_fade.sh   one 10-episode job on seed 1 (output in prereturn_fade_smoke_<commit>)
#   DRY=1   2026-10-20_prereturn_fade.sh   print the jobs without submitting
#   2026-10-20_prereturn_fade.sh           the 80 shards and their continuations
# Run on the Woody frontend.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
[[ -n "${DRY:-}" ]] || git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V" >&2
git merge-base --is-ancestor 18c7091 HEAD || { echo "ERROR: checkout lacks 18c7091 (per-step consumption)" >&2; exit 1; }
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; S5=$W/seeds2000_509ef6e; PY="${MT2_VENV:?set MT2_VENV to the mt2 venv}/bin/python"
if [[ -n "${SMOKE:-}" ]]; then
  IV=$W/interventions/prereturn_fade_smoke_$V; SEEDS="1"; SHARDS="1"; EPISODES=10
else
  IV=$W/interventions/prereturn_fade_$V; SEEDS="1 2 3 4 5"; SHARDS=$(seq 1 16); EPISODES=4000
fi
[[ -n "${DRY:-}" || ! -e $IV/submitted_jobs.txt ]] || { echo "ERROR: $IV already submitted" >&2; exit 1; }
mkdir -p $IV
JOBS=$IV/submitted_jobs.txt; [[ -n "${DRY:-}" ]] || : > $JOBS
for s in $SEEDS; do
  run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml; ro=$S5/readouts
  [[ -f $RUNS/$run/model_002000.pt && -f $cfg && -f $ro/${run}_readout_c.npz && -f $ro/${run}_readout_h.npz ]] \
    || { echo "ERROR: checkpoint, config or read-outs missing for $run" >&2; exit 1; }
  "$PY" -c "import numpy as np, sys; assert 'home_water_weights' in np.load(sys.argv[1]).files" $ro/${run}_readout_c.npz \
    || { echo "ERROR: no home_water read-out in $ro/${run}_readout_c.npz" >&2; exit 1; }
  for k in $SHARDS; do
    name=pf_B${s}_$k; out=$IV/${run}_002000_prereturn_fade_shard$k.csv
    [[ ! -e $out ]] || { echo "ERROR: $out exists" >&2; exit 1; }
    args=(--experiment fade --fade-hold shadow --edit-state c --hold-steps 16 --follow-steps 32
          --edit-target home_offset --eligibility pre_return --lead-steps 12 --replay --needs thirsty,hungry,fed
          --episodes $EPISODES --intervene-prob 0.9 --collection-seed $((9000 + 100 * s + k)) --run-id $run --ckp 2000
          --config-path $cfg --runs-dir $RUNS --debug --readout $ro/${run}_readout_c.npz
          --readout-h $ro/${run}_readout_h.npz --out-csv $out)
    if [[ -n "${DRY:-}" ]]; then echo "[$name] ${args[*]}" >&2; continue; fi
    j=$(sbatch --parsable --job-name=$name scripts/cluster/mt2_intervene_tinyfat.slurm "${args[@]}"); j=${j%;*}
    echo "$name $j woody" >> $JOBS
    [[ -n "${SMOKE:-}" ]] && continue
    log=$(scontrol show job "$j" | grep -o "StdOut=[^ ]*" | cut -d= -f2)
    [[ -n $log ]] || { echo "ERROR: no log path for job $j" >&2; exit 1; }
    c=$(sbatch --parsable --dependency=afterany:$j --job-name=${name}_cont \
        scripts/cluster/mt2_continue_tinyfat.slurm "$log" "${args[@]}"); c=${c%;*}
    echo "${name}_cont $c woody" >> $JOBS
  done
done
[[ -n "${DRY:-}" ]] || echo "submitted $(wc -l < $JOBS) jobs on Woody (list: $JOBS): $IV" >&2
