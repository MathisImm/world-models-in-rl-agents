#!/bin/bash
# The rest of 2026-10-20_prereturn_fade.sh on TinyFat (23 October; results tree II.2.h). On Woody 34 of its 80 shards
# ran to the end (seeds 1-2, seed 3 shards 1-2; prereturn_fade_2afefad); the other 46 and their continuations were held
# by an admin for days and were cancelled (Mathis, 23 Oct). This submits every shard whose output is missing, with the
# same intervene arguments and collection seeds (9000 + 100 s + k) into the same folder, each with a continuation job
# for the 24 h limit. The checkout must be at the commit the Woody shards ran (2afefad) or later without changes to
# intervene.py, so the shards stay one run. Run on the TinyFat frontend; DRY=1 prints the jobs.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
[[ -n "${DRY:-}" ]] || git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V" >&2
git diff --quiet 2afefad HEAD -- src/rlmt_repro/collection/intervene.py \
  || { echo "ERROR: intervene.py changed since 2afefad, the commit of the Woody shards" >&2; exit 1; }
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; S5=$W/seeds2000_509ef6e; PY="${MT2_VENV:?set MT2_VENV to the mt2 venv}/bin/python"
IV=$W/interventions/prereturn_fade_2afefad
[[ -d $IV ]] || { echo "ERROR: $IV missing" >&2; exit 1; }
JOBS=$IV/submitted_jobs_tinyfat.txt
[[ -n "${DRY:-}" || ! -e $JOBS ]] || { echo "ERROR: $JOBS exists: already submitted" >&2; exit 1; }
[[ -n "${DRY:-}" ]] || : > $JOBS
n=0
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml; ro=$S5/readouts
  [[ -f $RUNS/$run/model_002000.pt && -f $cfg && -f $ro/${run}_readout_c.npz && -f $ro/${run}_readout_h.npz ]] \
    || { echo "ERROR: checkpoint, config or read-outs missing for $run" >&2; exit 1; }
  "$PY" -c "import numpy as np, sys; assert 'home_water_weights' in np.load(sys.argv[1]).files" $ro/${run}_readout_c.npz \
    || { echo "ERROR: no home_water read-out in $ro/${run}_readout_c.npz" >&2; exit 1; }
  for k in $(seq 1 16); do
    name=pf_B${s}_$k; out=$IV/${run}_002000_prereturn_fade_shard$k.csv
    [[ -e $out ]] && continue   # ran on Woody
    args=(--experiment fade --fade-hold shadow --edit-state c --hold-steps 16 --follow-steps 32
          --edit-target home_offset --eligibility pre_return --lead-steps 12 --replay --needs thirsty,hungry,fed
          --episodes 4000 --intervene-prob 0.9 --collection-seed $((9000 + 100 * s + k)) --run-id $run --ckp 2000
          --config-path $cfg --runs-dir $RUNS --debug --readout $ro/${run}_readout_c.npz
          --readout-h $ro/${run}_readout_h.npz --out-csv $out)
    n=$((n + 1))
    if [[ -n "${DRY:-}" ]]; then echo "[$name] ${args[*]}" >&2; continue; fi
    j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=$name \
        scripts/cluster/mt2_intervene_tinyfat.slurm "${args[@]}"); j=${j%;*}
    echo "$name $j tinyfat" >> $JOBS
    log=$(scontrol -M tinyfat show job "$j" | grep -o "StdOut=[^ ]*" | cut -d= -f2)
    [[ -n $log ]] || { echo "ERROR: no log path for job $j" >&2; exit 1; }
    c=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --dependency=afterany:$j \
        --job-name=${name}_cont scripts/cluster/mt2_continue_tinyfat.slurm "$log" "${args[@]}"); c=${c%;*}
    echo "${name}_cont $c tinyfat" >> $JOBS
  done
done
echo "$n shards missing$([[ -n "${DRY:-}" ]] && echo " (dry run)" || echo ", submitted with continuations: $JOBS")" >&2
