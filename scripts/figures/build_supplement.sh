#!/bin/bash
# Rebuilds every generated table and figure of the supplement from the collected results (13 October 2026).
#   RESULTS       the paper results folder (collect_paper_results.py --dest)
#   PAPER         the manuscript folder (figures/ and tables/ are written there)
#   STATUS        the shard status table (shard_status.py) the sample sizes are read from
#   WORK_PREFIX   the cluster work directory the status table's paths start with
#   TREE          (optional) the results tree, progress.json: every checked claim must have a node there
# The figure data (figdata_act1/2/3.py --out-dir $RESULTS/figdata/act1..3) must be current; the path-fade phase table is
# rebuilt from its saved rows unless PHASE_FULL=1 (about 20 minutes).
set -euo pipefail
: "${RESULTS:?set RESULTS}" "${PAPER:?set PAPER}" "${STATUS:?set STATUS}" "${WORK_PREFIX:?set WORK_PREFIX}"
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
A=scripts/analysis; F=scripts/figures; T=$PAPER/tables; G=$PAPER/figures
$PY $F/figS_act1.py --data "$RESULTS/figdata/act1" --out "$G/figS_act1.pdf"
$PY $F/figS_behaviour.py --data "$RESULTS/figdata/act1" --out "$G/figS_behaviour.pdf"
$PY $F/figS_act2.py --data "$RESULTS/figdata/act2" --out "$G/figS_act2.pdf"
$PY $F/figS_act3.py --data "$RESULTS/figdata/act3" --out "$G/figS_act3.pdf" --out-training "$G/figS_act3_training.pdf" \
  --out-steps "$G/figS_act3_steps.pdf" --textdata "$RESULTS/textdata"
$PY $A/body_readouts.py --readouts-dir "$RESULTS/appendix/act3/a_body_readouts/raw" --out-csv "$RESULTS/body_readouts.csv" \
  --out-tex "$T/supp_body_readouts.tex" > /dev/null
$PY $A/probe_tables.py --results "$RESULTS" --out-tex "$T/supp_probes.tex" --out-csv "$RESULTS/probe_cells_2000.csv"
$PY $A/spawn_home_summary.py "$RESULTS"/appendix/A3_spawn/a3_spawn/raw/act1_controls_73fe140/spawn_home/*.csv \
  --tex "$T/supp_spawn.tex" > /dev/null
$PY $A/behaviour_curve.py "$RESULTS"/main/act1/m1_training/raw/behaviour_curve_222d629/*_excursions.csv \
  --metrics share_returned,share_drank_elsewhere,share_ended,efficiency,retrace_share \
  --tex "$T/supp_behaviour_training.tex" > /dev/null
if [[ ${PHASE_FULL:-0} == 1 ]]; then
  $PY $A/path_fade_phase.py --results "$RESULTS" --out-csv "$RESULTS/path_fade_phase.csv" --out-tex "$T/supp_path_phase.tex"
else
  $PY $A/path_fade_phase.py --rows "$RESULTS/path_fade_phase.csv" --out-tex "$T/supp_path_phase.tex"
fi
$PY $A/prereturn_variants.py --results "$RESULTS" --out-csv "$RESULTS/prereturn_variants_s1.csv" \
  --out-tex "$T/supp_prereturn_variants.tex"
$PY $A/sample_tables.py --results "$RESULTS" --status "$STATUS" --work-prefix "$WORK_PREFIX" \
  --out-csv "$RESULTS/sample_sizes_runs.csv" --out-tex "$T/supp_samples.tex"
$PY $A/sample_by_need.py --figdata "$RESULTS/figdata" --out-csv "$RESULTS/sample_sizes_by_need.csv" \
  --out-tex "$T/supp_need_samples.tex" > /dev/null
# every number the text wraps as \claim must still match the results; a mismatch stops here
$PY $A/check_claims.py --results "$RESULTS" --tex "$PAPER/main.tex" "$PAPER/supplement_body.tex" ${TREE:+--tree "$TREE"}
echo "supplement tables and figures rebuilt in $T and $G; claims checked"
