#!/bin/bash
# Re-run, as committed scripts on a Woody compute node, the analyses of 5-6 October that were first run inline
# (6 October), on the data behind the ledger numbers; one job, outputs in $W/analysis_verify_<commit>/. Run on the Woody
# frontend with MT2_VENV set to the mt2 environment.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
VENV="${MT2_VENV:?set MT2_VENV to the mt2 environment}"; mkdir -p $W/logs
O=$W/analysis_verify_$V; mkdir -p $O
A="python scripts/analysis"
B=mt2_s64_structds_tiles0064_s1; BP=$W/sweep64/activations/episodes/${B}_005000/pool; IV=$W/interventions/confirm_fcf0120
TW=$(for t in $W/probe_round_fcf0120/w_*; do echo -n " --twins $t"; done)
cmds=(
  "$A/probe_summary.py --root $W/probe_round_d4dabde --part position > $O/probe_round_position.txt"
  "$A/probe_summary.py --root $W/probe_round_d4dabde --part memory --specificity > $O/probe_round_memory.txt"
  "$A/probe_summary.py --root $W/probe_round_d4dabde --part memory --baseline buffer32 > $O/probe_round_memory_buffer32.txt"
  "$A/probe_summary.py --root $W/probe_round_9d5eae1/regrowth --part position > $O/regrowth_position.txt"
  "$A/probe_summary.py --root $W/probe_round_9d5eae1/regrowth --part memory > $O/regrowth_memory.txt"
  "$A/width_pairs.py $TW --partners $W/probe_round_d4dabde --partners $W/probe_round_9d5eae1/regrowth --twin-retention $W/retention_width_fcf0120/*age16.csv --partner-retention $W/retention_8db1d0f/mt2_s64_structds_tiles00{16,64}_s1_age16.csv $W/retention_regrowth_9d5eae1/*age16.csv > $O/width_pairs.txt"
  "$A/refit_summary.py $W/matched_refit_3f98818/{B_s1,B_s2,B_s3,sbig}_past_offset_{8_age16,16_age32}.csv --x obs_hist8 > $O/refit_paths.txt"
  "$A/refit_summary.py $W/matched_refit_3f98818/*spawn_offset_age32.csv --x obs > $O/refit_spawn.txt"
  "$A/retention_summary.py $W/retention_regrowth_9d5eae1/*age16.csv $W/retention_8db1d0f/mt2_s64_unstr_tiles0032_s1_age16.csv > $O/retention_regrowth.txt"
  "$A/retention_summary.py $W/retention_matched_24197bf/*.csv > $O/retention_matched.txt"
  "$A/edit_crosstalk.py $W/readouts_dba2c7b/mt2_s64_{structds_tiles0064,structds_tiles0045,unstr_tiles0064}_s1_readout_c.npz > $O/edit_crosstalk.txt"
  "$A/harvest_pauses.py --episodes-dir $BP > $O/harvest_pauses.txt"
  "$A/seen_tiles.py --episodes-dir $BP --map-size 64 --map-center 32 > $O/seen_tiles.txt"
  "$A/cell_scale.py $(for s in 1 2 3 4 5; do echo -n " --episodes-dir $W/seeds2000_509ef6e/activations/episodes/mt2_s64_structds_tiles0064_s${s}_002000/pool"; done) > $O/cell_scale.txt"
  "$A/position_edit.py $IV/${B}_position_hold0.csv > $O/position_release.txt"
  "$A/position_edit.py --pool $IV/${B}_position_hold16_shard1.csv $IV/${B}_position_hold16_shard2.csv > $O/position_held.txt"
  "$A/necessity.py $IV/${B}_fade_thirsty_shard*.csv --steps 4,8,16 --ended-holds keep --split-alignment > $O/water_fade_split.txt"
)
body="source $VENV/bin/activate; cd $MT2_REPO; set -e"
for c in "${cmds[@]}"; do body="$body; echo '>>> $(echo "$c" | cut -c1-80)'; $c"; done
sbatch --parsable --constraint=icx --time=06:00:00 --cpus-per-task=8 --job-name=verify_analyses \
  --output=$W/logs/verify_analyses_%j.log --wrap "$body"
echo "outputs -> $O"
