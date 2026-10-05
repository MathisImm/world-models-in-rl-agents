#!/bin/bash
# Returns on B (results tree I.4.b): the length-matched random-walk and shortest-path references for the excursions of
# 2026-10-05_ready_leaves.sh (the pilots' "returns at 30-50x a random walk"), one job on TinyFat (5 October).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"; B=mt2_s64_structds_tiles0064_s1
sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=rn_B scripts/cluster/mt2_analysis_tinyfat.slurm \
  retrace_null.py --episodes-dir $W/sweep64/activations/episodes/${B}_005000/pool \
  --trips $W/behaviour_confirm_fcf0120/${B}_005000_excursions_trips.csv
