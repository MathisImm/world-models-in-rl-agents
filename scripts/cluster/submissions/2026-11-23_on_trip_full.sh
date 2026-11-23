#!/bin/bash
# The main-water fade on trips (Fig. 3c; --eligibility on_trip; results tree II.2.f), the full re-collection after the
# checks and pilot of 2026-11-22_trip_turn_checks_pilot.sh passed at 367a041 (23 November): five structured-64 seeds
# at 2,000, eight shards each, thirsty and hungry-and-fed, the protocol and collection seeds of the originals
# (home_fade_consumption_c5faa79: 3000 + 100 s + 60 + k; home_fade_needs_5d0b038: 3000 + 100 s + 70 + k; k = 1-8;
# 2,500 episodes per shard). The pilot's two shards (seed 1, shard 1) are already in home_fade_trip_367a041, so this
# adds the other 78 there. That is valid only while the collection code is the pilot's: the script stops if anything
# under src/ changed since 367a041 apart from replay_events.py (an analysis helper, 24bb600). Run on the TinyFat
# frontend.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
git diff --quiet 367a041 HEAD -- src ':(exclude)src/rlmt_repro/replay_events.py' \
  || { echo "ERROR: the code under src/ changed since the pilot (367a041); collect into a new folder" >&2; exit 1; }
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; RO=$W/seeds2000_509ef6e/readouts; IV=$W/interventions/home_fade_trip_367a041
[[ -d $IV ]] || { echo "ERROR: no pilot folder $IV" >&2; exit 1; }
[[ ! -e $IV/submitted_jobs.txt ]] || { echo "ERROR: $IV/submitted_jobs.txt exists: already submitted" >&2; exit 1; }
JOBS=$IV/submitted_jobs.txt; : > "$JOBS"
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
n=0
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml
  [[ -f $RO/${run}_readout_c.npz && -f $RO/${run}_readout_h.npz && -f $RUNS/$run/model_002000.pt && -f $cfg ]] || {
    echo "ERROR: read-outs, config or checkpoint missing for $run" >&2; exit 1; }
  common=(--experiment fade --fade-hold shadow --edit-state c --hold-steps 16 --follow-steps 16 --edit-target home_offset
          --eligibility on_trip --min-distance 4 --max-distance 8 --require-approach --episodes 2500 --intervene-prob 0.9
          --run-id $run --ckp 2000 --config-path $cfg --runs-dir $RUNS --debug --readout $RO/${run}_readout_c.npz
          --readout-h $RO/${run}_readout_h.npz)
  for k in $(seq 1 8); do
    for spec in "hft thirsty 60 thirsty" "hgt hungry,fed 70 hungry_fed"; do
      read -r tag needs off name <<< "$spec"
      out=$IV/${run}_002000_home_fade_${name}_shard$k.csv
      if [[ -e $out ]]; then echo "exists, skipped: ${out##*/}"; continue; fi
      j=$("${SB[@]}" --job-name=${tag}_s${s}_$k scripts/cluster/mt2_intervene_tinyfat.slurm "${common[@]}" \
          --needs $needs --collection-seed $((3000 + 100 * s + off + k)) --out-csv "$out")
      echo "${tag}_s${s}_$k ${j%;*}" >> "$JOBS"; n=$((n + 1))
    done
  done
done
echo "submitted $n jobs -> $IV (list: $JOBS)"
