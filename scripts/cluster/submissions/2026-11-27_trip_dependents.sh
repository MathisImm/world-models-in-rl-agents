#!/bin/bash
# The dependents of the pre-return re-collection on trips (III.1.j, prereturn_trip_6f46848, landed 27 Nov), re-collected
# with --eligibility trip_turn (Mathis, 27 Nov): each job is its original's design and collection seed with the turn of
# a returned trip drawn at random per agent and episode instead of the per-life turn.
#   fade   the main-water fade before the turn (results tree II.2.h; prereturn_fade_2afefad, 2026-10-20_prereturn_fade.sh
#          and 2026-10-23_prereturn_fade_tinyfat.sh): structured 64, five seeds at 2,000, 16 shards of 4,000 episodes,
#          collection seeds 9000 + 100 s + k, seeds2000_509ef6e read-outs on c and h -> prereturn_fade_trip_<commit>;
#   train  thirst 12 steps before the turn over training (Fig. S6d; the training check of III.1.j): structured 64, five
#          seeds at 200, 400 and 1,000, 8,000 episodes each (2,000 is prereturn_trip_6f46848):
#            seed 1 at 200   peak_B200_3bb7060 read-out, collection seed 2120 (2026-10-05_B_update200.sh);
#            seed 1 at 400   peak_B_509ef6e read-out, 2020 (2026-10-05_peak_seeds_body.sh);
#            seeds 2-5 at 200 and 400  trainlen_use_f833075 read-outs, 5000 + 100 s (+ 50 at 400) + 20
#                            (2026-10-07_trainlen_use_seeds.sh);
#            every seed at 1,000  update1000_dfe613a read-outs, 6000 + 100 s + 20 (2026-10-07_update1000.sh)
#          -> prereturn_trip_training_<commit>.
# trip_turn admits about 3x the old rule's events per episode (pilots, 23 Nov), so every job gets its continuation at once
# (mt2_continue_tinyfat.slurm, afterany; a finished first job leaves nothing to do). Run on the TinyFat frontend.
# DRY=1 prints the jobs instead of submitting; PART=fade or PART=train submits one part only.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
[[ -n "${DRY:-}" ]] || git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V" >&2
git merge-base --is-ancestor 367a041 HEAD || { echo "ERROR: checkout lacks 367a041 (trip_turn on the fixed trips)" >&2; exit 1; }
git diff --quiet 6f46848 HEAD -- src/rlmt_repro/collection/ src/rlmt_repro/probing/behaviour.py \
  || { echo "ERROR: the collection code changed since 6f46848, the commit of prereturn_trip" >&2; exit 1; }
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
PY="${MT2_VENV:?set MT2_VENV to the mt2 venv}/bin/python"
RUNS=$W/runs; LOGS=$HOME/logs/mt2
PART=${PART:-all}
[[ $PART == all || $PART == fade || $PART == train ]] || { echo "ERROR: PART must be fade, train or unset" >&2; exit 2; }
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
n=0

submit() {  # jobs-file tag args...: the job and its continuation
  local jobs=$1 tag=$2; shift 2
  if [[ -n "${DRY:-}" ]]; then echo "[$tag] ${*}" >&2; n=$((n + 1)); return; fi
  local j c
  j=$("${SB[@]}" --job-name=$tag scripts/cluster/mt2_intervene_tinyfat.slurm "$@"); j=${j%;*}
  echo "$tag $j" >> "$jobs"
  c=$("${SB[@]}" --dependency=afterany:$j --job-name=${tag}_cont scripts/cluster/mt2_continue_tinyfat.slurm \
      "$LOGS/intervene_${tag}_$j.log" "$@"); c=${c%;*}
  echo "${tag}_cont $c" >> "$jobs"; n=$((n + 1))
}

start() {  # folder: refuses a folder already submitted, prints the jobs file
  local iv=$1
  [[ -n "${DRY:-}" || ! -e $iv/submitted_jobs.txt ]] || { echo "ERROR: $iv already submitted" >&2; exit 1; }
  mkdir -p "$iv"; [[ -n "${DRY:-}" ]] || : > "$iv/submitted_jobs.txt"
  echo "$iv/submitted_jobs.txt"
}

if [[ $PART != train ]]; then
  IV=$W/interventions/prereturn_fade_trip_$V; JOBS=$(start "$IV"); S5=$W/seeds2000_509ef6e/readouts
  for s in 1 2 3 4 5; do
    run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml
    [[ -f $RUNS/$run/model_002000.pt && -f $cfg && -f $S5/${run}_readout_c.npz && -f $S5/${run}_readout_h.npz ]] \
      || { echo "ERROR: checkpoint, config or read-outs missing for $run" >&2; exit 1; }
    "$PY" -c "import numpy as np, sys; assert 'home_water_weights' in np.load(sys.argv[1]).files" $S5/${run}_readout_c.npz \
      || { echo "ERROR: no home_water read-out in $S5/${run}_readout_c.npz" >&2; exit 1; }
    for k in $(seq 1 16); do
      out=$IV/${run}_002000_prereturn_fade_shard$k.csv
      [[ ! -e $out ]] || { echo "ERROR: $out exists" >&2; exit 1; }
      submit "$JOBS" pft_B${s}_$k --experiment fade --fade-hold shadow --edit-state c --hold-steps 16 --follow-steps 32 \
        --edit-target home_offset --eligibility trip_turn --lead-steps 12 --replay --needs thirsty,hungry,fed \
        --episodes 4000 --intervene-prob 0.9 --collection-seed $((9000 + 100 * s + k)) --run-id $run --ckp 2000 \
        --config-path $cfg --runs-dir $RUNS --debug --readout $S5/${run}_readout_c.npz \
        --readout-h $S5/${run}_readout_h.npz --out-csv $out
    done
  done
fi

if [[ $PART != fade ]]; then
  IV=$W/interventions/prereturn_trip_training_$V; JOBS=$(start "$IV")
  for ckp in 200 400 1000; do
    c6=$(printf %06d $ckp)
    for s in 1 2 3 4 5; do
      run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml
      if (( ckp == 1000 )); then ro=$W/update1000_dfe613a/readouts/${run}_001000_readout_c.npz; seed=$((6000 + 100 * s + 20))
      elif (( s == 1 && ckp == 200 )); then ro=$W/peak_B200_3bb7060/readouts/${run}_readout_c.npz; seed=2120
      elif (( s == 1 )); then ro=$W/peak_B_509ef6e/readouts/${run}_readout_c.npz; seed=2020
      else ro=$W/trainlen_use_f833075/readouts/${run}_${c6}_readout_c.npz; seed=$((5000 + 100 * s + (ckp == 400 ? 50 : 0) + 20))
      fi
      [[ -f $RUNS/$run/model_$c6.pt && -f $cfg && -f $ro ]] \
        || { echo "ERROR: checkpoint, config or read-out missing for $run at $ckp ($ro)" >&2; exit 1; }
      out=$IV/${run}_${c6}_water_thirst_lead12.csv
      [[ ! -e $out ]] || { echo "ERROR: $out exists" >&2; exit 1; }
      submit "$JOBS" ptr_s${s}_$ckp --experiment obs_patch --patch-steps 16 --patch-value 10 --edit-target water_offset \
        --eligibility trip_turn --lead-steps 12 --replay --collection-seed $seed --run-id $run --ckp $ckp \
        --config-path $cfg --runs-dir $RUNS --debug --readout $ro --follow-steps 24 --needs thirsty,hungry,fed \
        --episodes 8000 --intervene-prob 0.9 --out-csv $out
    done
  done
fi
[[ -n "${DRY:-}" ]] && echo "$n jobs (dry run)" >&2 || echo "submitted $n jobs with their continuations" >&2
