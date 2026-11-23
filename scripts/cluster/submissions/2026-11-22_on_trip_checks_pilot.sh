#!/bin/bash
# --eligibility on_trip (edcf8ef): the checks and a pilot before the main-water fade is re-collected on trips
# (Fig. 3c; results tree II.2.f; 22 November). Run on the TinyFat frontend.
#
#   1. identity: the same short collections under --eligibility walking and home_trip with the code before the rule
#      (a worktree at 1e1d245) and with it must give byte-identical tables (mt2_on_trip_identity.slurm, 40 episodes,
#      seed 1 at 2,000): the rule changes nothing for the other edits.
#   2. prefix: on 300 recorded lives (structured 64, seed 1, update 2,000), the rule's answer from the life so far
#      equals the trips Fig. 2 finds in hindsight at every age at least 4 tiles from the main water
#      (check_on_trip_prefix.py).
#   3. pilot: shard 1 of seed 1 of both re-collections, exactly as the full run will submit them - thirsty
#      (as home_fade_consumption_c5faa79) and hungry and fed (as home_fade_needs_5d0b038), with --eligibility on_trip
#      in place of home_trip and the same collection seeds. Read: events per arm against the originals' shard 1, every
#      event with a trip_start, run time. If the checks pass, the full run adds the other 78 shards.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
git merge-base --is-ancestor edcf8ef HEAD || { echo "ERROR: checkout lacks edcf8ef (--eligibility on_trip)" >&2; exit 1; }
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; S5=$W/seeds2000_509ef6e; RO=$S5/readouts
OUT=$W/on_trip_checks_$V; IV=$W/interventions/home_fade_trip_$V
[[ ! -e $OUT/submitted_jobs.txt ]] || { echo "ERROR: $OUT already submitted" >&2; exit 1; }
mkdir -p "$OUT" "$IV"
JOBS=$OUT/submitted_jobs.txt; : > "$JOBS"
OLD=$W/worktrees/pre_on_trip_1e1d245
if [[ ! -d $OLD ]]; then
  git worktree add --detach "$OLD" 1e1d245
fi
[[ $(git -C "$OLD" rev-parse --short HEAD) == 1e1d245 ]] || { echo "ERROR: $OLD is not at 1e1d245" >&2; exit 1; }
run=mt2_s64_structds_tiles0064_s1; cfg=configs/mt2/sweep64/$run.yaml
[[ -f $RO/${run}_readout_c.npz && -f $RO/${run}_readout_h.npz && -f $RUNS/$run/model_002000.pt ]] || {
  echo "ERROR: read-outs or checkpoint missing for $run" >&2; exit 1; }
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)

j=$("${SB[@]}" --job-name=ot_identity scripts/cluster/mt2_on_trip_identity.slurm "$OLD" "$PWD" "$OUT/identity" \
    "$run" "$cfg" "$RO" "$RUNS" 40)
echo "ot_identity ${j%;*}" >> "$JOBS"
pool=$S5/activations/episodes/${run}_002000/pool
[[ -d $pool ]] || { echo "ERROR: no episode pool $pool" >&2; exit 1; }
j=$("${SB[@]}" --job-name=ot_prefix scripts/cluster/mt2_analysis_tinyfat.slurm check_on_trip_prefix.py \
    --episodes-dir "$pool" --lives 300 --seed 0 --out-csv "$OUT/prefix_${run}_002000.csv")
echo "ot_prefix ${j%;*}" >> "$JOBS"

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
cat "$JOBS"
echo "submitted 4 jobs -> $OUT, $IV"
