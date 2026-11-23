#!/bin/bash
# The trip definition changed (behaviour.excursions: a drink elsewhere ends a trip from its start; the turn is the last
# age at the largest Manhattan distance) and --eligibility trip_turn puts the pre-return patch on trips (22 November).
# Checks and pilots before Fig. 3c (on_trip) and Fig. 4b, c (trip_turn) are re-collected. Run on the TinyFat frontend.
#
#   1. identity: the rules that do not read trips (walking, home_trip, nearest_water, pre_return) give byte-identical
#      tables with the code before on_trip (the worktree at 1e1d245) and now (mt2_rule_identity.slurm, 40 episodes,
#      structured 64 seed 1 at 2,000);
#   2. prefix: on_trip on the life so far equals the trips in hindsight (check_on_trip_prefix.py, 300 lives; it
#      stopped at 1e1d245..32097bf on a main water that changed on the way out);
#   3. on_trip pilot: shard 1 of seed 1 of the Fig. 3c re-collection (thirsty; hungry and fed), as in
#      2026-11-22_on_trip_checks_pilot.sh, which stopped on the same main water;
#   4. trip_turn pilot: thirst patched 12 steps before the turn, as the Fig. 4b, c runs (prereturn_consumption_2b49264
#      on structured 64, prereturn_u45_1075982 on unstructured 45; same collection seeds, seed 1), 1,000 episodes of
#      their 8,000, then check_trip_turn_events.py on both. Read: events per arm against the originals, run time.
#
# Submitted at 789e0ed; its jobs 2-4 were cancelled when trips came to end beside the main water rather than with it
# in view, and the script was run again with IDENTITY=0: check 1 does not read trips, so 789e0ed's covers it.
# At d558cda, the 3c thirsty shard and both trip_turn pilots stopped on a main water that changed during a trip, and
# the prefix check disagreed (the search kept the main water of where it started); run again with IDENTITY=0 after the fix.
set -euo pipefail
IDENTITY=${IDENTITY:-1}
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; S5=$W/seeds2000_509ef6e; RO=$S5/readouts
OUT=$W/trip_turn_checks_$V; IV=$W/interventions/home_fade_trip_$V; PT=$W/interventions/prereturn_trip_pilot_$V
[[ ! -e $OUT/submitted_jobs.txt ]] || { echo "ERROR: $OUT already submitted" >&2; exit 1; }
mkdir -p "$OUT" "$IV" "$PT"
JOBS=$OUT/submitted_jobs.txt; : > "$JOBS"
OLD=$W/worktrees/pre_on_trip_1e1d245
[[ $(git -C "$OLD" rev-parse --short HEAD) == 1e1d245 ]] || { echo "ERROR: $OLD is not at 1e1d245" >&2; exit 1; }
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
run=mt2_s64_structds_tiles0064_s1; cfg=configs/mt2/sweep64/$run.yaml
[[ -f $RO/${run}_readout_c.npz && -f $RO/${run}_readout_h.npz && -f $RUNS/$run/model_002000.pt ]] || {
  echo "ERROR: read-outs or checkpoint missing for $run" >&2; exit 1; }

if [[ $IDENTITY == 1 ]]; then
  j=$("${SB[@]}" --job-name=tt_identity scripts/cluster/mt2_rule_identity.slurm "$OLD" "$PWD" "$OUT/identity" \
      "$run" "$cfg" "$RO" "$RUNS" 40)
  echo "tt_identity ${j%;*}" >> "$JOBS"
fi
pool=$S5/activations/episodes/${run}_002000/pool
j=$("${SB[@]}" --job-name=tt_prefix scripts/cluster/mt2_analysis_tinyfat.slurm check_on_trip_prefix.py \
    --episodes-dir "$pool" --lives 300 --seed 0 --out-csv "$OUT/prefix_${run}_002000.csv")
echo "tt_prefix ${j%;*}" >> "$JOBS"

s=1; k=1
common=(--experiment fade --fade-hold shadow --edit-state c --hold-steps 16 --follow-steps 16 --edit-target home_offset
        --eligibility on_trip --min-distance 4 --max-distance 8 --require-approach --episodes 2500 --intervene-prob 0.9
        --run-id $run --ckp 2000 --config-path $cfg --runs-dir $RUNS --debug --readout $RO/${run}_readout_c.npz
        --readout-h $RO/${run}_readout_h.npz)
j=$("${SB[@]}" --job-name=hft_s${s}_$k scripts/cluster/mt2_intervene_tinyfat.slurm "${common[@]}" --needs thirsty \
    --collection-seed $((3000 + 100 * s + 60 + k)) --out-csv $IV/${run}_002000_home_fade_thirsty_shard$k.csv)
echo "hft_s${s}_$k ${j%;*}" >> "$JOBS"
j=$("${SB[@]}" --job-name=hgt_s${s}_$k scripts/cluster/mt2_intervene_tinyfat.slurm "${common[@]}" --needs hungry,fed \
    --collection-seed $((3000 + 100 * s + 70 + k)) --out-csv $IV/${run}_002000_home_fade_hungry_fed_shard$k.csv)
echo "hgt_s${s}_$k ${j%;*}" >> "$JOBS"

pilots=(); deps=()
for spec in "$run $RO/${run}_readout_c.npz $((3000 + 100 * s + 31))" \
            "mt2_s64_unstr_tiles0045_s1 $W/neighbours_use_a778386/readouts/mt2_s64_unstr_tiles0045_s1_readout_c.npz $((8500 + 10 * s + 1))"; do
  read -r r ro seed <<< "$spec"
  c=configs/mt2/sweep64/$r.yaml
  [[ -f $ro && -f $c && -f $RUNS/$r/model_002000.pt ]] || { echo "ERROR: read-out, config or checkpoint missing for $r" >&2; exit 1; }
  out=$PT/${r}_002000_water_thirst_lead12.csv
  j=$("${SB[@]}" --job-name=ptt_${r#mt2_s64_} scripts/cluster/mt2_intervene_tinyfat.slurm --experiment obs_patch \
      --patch-steps 16 --patch-value 10 --edit-target water_offset --eligibility trip_turn --lead-steps 12 --replay \
      --collection-seed $seed --run-id $r --ckp 2000 --config-path $c --runs-dir $RUNS --debug --readout $ro \
      --follow-steps 24 --needs thirsty,hungry,fed --episodes 1000 --intervene-prob 0.9 --out-csv $out)
  echo "ptt_${r#mt2_s64_} ${j%;*}" >> "$JOBS"
  pilots+=(--events "$out"); deps+=("${j%;*}")
done
j=$("${SB[@]}" --job-name=ptt_check --dependency=afterok:$(IFS=:; echo "${deps[*]}") \
    scripts/cluster/mt2_analysis_tinyfat.slurm check_trip_turn_events.py "${pilots[@]}" --lead-steps 12 \
    --out-csv "$OUT/trip_turn_pilot_check.csv")
echo "ptt_check ${j%;*}" >> "$JOBS"
cat "$JOBS"
echo "submitted $(wc -l < "$JOBS") jobs -> $OUT, $IV, $PT"
