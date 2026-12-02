#!/bin/bash
# Rebuilds every generated table and figure of the supplement from the results, then checks every number of the
# paper against them (check_claims.py with the claims list paper/claims.csv).
#   RESULTS       the results folder (the unpacked source data)
#   PAPER         the output folder: the tables go to $PAPER/tables, the figures to $PAPER/figures
#   STATUS        the shard status table (shard_status.py) the sample sizes are read from
#   WORK_PREFIX   the cluster work directory the status table's paths start with
# The figure data (figdata_act1/2/3.py --out-dir $RESULTS/figdata/act1..3) must be current, and so must the list of the
# intervention files they, the text data and the claims read ($RESULTS/used_interventions.csv, used_interventions.py).
set -euo pipefail
: "${RESULTS:?set RESULTS}" "${PAPER:?set PAPER}" "${STATUS:?set STATUS}" "${WORK_PREFIX:?set WORK_PREFIX}"
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
A=scripts/analysis; F=scripts/figures; T=$PAPER/tables; G=$PAPER/figures
mkdir -p "$T" "$G"
$PY $F/figS_network.py --out "$G/figS_network.pdf"
$PY $F/figS_maps.py --data "$RESULTS/figdata/fig5" --out "$G/figS_maps.pdf"
$PY $F/figS_act1.py --data "$RESULTS/figdata/act1" --out-bound "$G/figS_bound.pdf" --out-training "$G/figS_training.pdf"
$PY $F/figS_behaviour.py --data "$RESULTS/figdata/act1" --out "$G/figS_behaviour.pdf"
$PY $F/figS_act2.py --data "$RESULTS/figdata/act2" --out "$G/figS_act2.pdf"
$PY $F/figS_act3.py --data "$RESULTS/figdata/act3" --out "$G/figS_act3.pdf" --out-training "$G/figS_act3_training.pdf" \
  --textdata "$RESULTS/textdata"
$PY $A/body_readouts.py --readouts-dir "$RESULTS/appendix/act3/a_body_readouts/raw" --out-csv "$RESULTS/body_readouts.csv" \
  --out-tex "$T/supp_body_readouts.tex" > /dev/null
$PY $A/probe_tables.py --results "$RESULTS" --out-tex "$T/supp_probes.tex" --kinds gain --out-csv "$RESULTS/probe_cells_2000.csv" --longer-tex "$T/supp_probes_longer.tex"
$PY $A/behaviour_curve.py "$RESULTS"/main/act1/m1_training/raw/behaviour_curve_222d629/*_excursions.csv \
  --metrics share_returned,share_drank_elsewhere,share_ended,efficiency,retrace_share \
  --tex "$T/supp_behaviour_training.tex" > /dev/null
$PY $A/feasibility_table.py --data-dir "$RESULTS/appendix/A7_environment/a7_map_choice/raw/feasibility_c2ad7c9" \
  --runs mt2_s64_structds_tiles0064_s1,mt2_s64_structds_tiles0045_s1,mt2_s64_structds_tiles0032_s1,mt2_s64_unstr_tiles0256_s1,mt2_s64_unstr_tiles0128_s1,mt2_s64_unstr_tiles0064_s1,mt2_s64_unstr_tiles0045_s1,mt2_s64_unstr_tiles0023_s1 \
  --chosen mt2_s64_structds_tiles0064_s1,mt2_s64_structds_tiles0045_s1,mt2_s64_unstr_tiles0064_s1,mt2_s64_unstr_tiles0045_s1 \
  --out-tex "$T/supp_map_choice.tex"
$PY $A/sample_tables.py --results "$RESULTS" --status "$STATUS" --work-prefix "$WORK_PREFIX" \
  --used "$RESULTS/used_interventions.csv" --out-csv "$RESULTS/sample_sizes_runs.csv" --out-tex "$T/supp_samples.tex"
# the 10-SD write limit and the shadow check on the fades the Act 2 figures draw (Methods, State Edits): skipped,
# stopped and shadow-drift shares per network
LIMIT_GROUPS=()
for item in m2_path_fade m2_path_fade_maps m2_home_fade m2_home_fade_consumption m2_home_fade_needs \
            m2_use_training m2_use_1000 m2_use_training_maps; do
  LIMIT_GROUPS+=(--group "$item=$RESULTS/main/act2/$item/raw/**/*fade*.csv")
done
$PY $A/edit_limit_shares.py --without-skip-file exclude --out-csv "$RESULTS/edit_limit_shares.csv" "${LIMIT_GROUPS[@]}" \
  > /dev/null
# Methods, Perceived Body: replay agreement of the pre-return runs behind Fig. 4b, c (thirst 12 steps before the turn;
# on trips since 27 Nov)
$PY $A/replay_agreement.py --out-csv "$RESULTS/replay_agreement.csv" \
  --group "m3_prereturn_trip=$RESULTS/main/act3/m3_prereturn_trip/raw/**/*_water_thirst_lead12*.csv" > /dev/null
# edit cross-talk (Supplementary S2.6; edit_crosstalk.py on the c read-outs behind Fig. 3)
$PY $A/crosstalk_table.py --csv "$RESULTS/appendix/act2/a2_edit_crosstalk/raw/edit_crosstalk_893548e/edit_crosstalk.csv" \
  --out-tex "$T/supp_crosstalk.tex" > /dev/null
$PY $A/sample_by_need.py --figdata "$RESULTS/figdata" --out-csv "$RESULTS/sample_sizes_by_need.csv" \
  --out-tex "$T/supp_need_samples.tex" > /dev/null
# every number of the paper (paper/claims.csv) must still match the results; a mismatch stops here
$PY $A/check_claims.py --results "$RESULTS" --claims paper/claims.csv
echo "supplement tables and figures rebuilt in $T and $G; claims checked"
