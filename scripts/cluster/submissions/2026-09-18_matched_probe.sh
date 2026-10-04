#!/bin/bash
# The age-matched control on the density ladder.
#
# Sparse rungs kill agents early and an agent that dies early stays near its spawn, so the positions probed on a
# sparse rung are drawn from a smaller region than on a dense one - which lifts the state read-out and every
# observation baseline together. Until that is ruled out, the ladder confounds "scarcity forced a representation"
# with "scarcity truncated the position distribution".
#
# No probe is re-fitted: episode_probes saved its test predictions with the record index each came from, so every
# fitted probe is scored again inside age bins of its own test set.
#
# The rungs are the six pilots plus the map-64 sweep rung at 0.56 %. They are two lineages, which is exactly why
# this is a control and not the curve - the curve is the structured sweep ladder (2026-09-18_sweep64_band.sh).
# The matched pair to watch is m64_unstr_0063 against m96_unstr_0150: same generator, 1.54 % against 1.63 %,
# different map size. Pooled, they agree to 1 % under the ratio and differ by 28 % in percentage points.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
PP=$W/probe_pilots
P="--partition=work,broadwell256,long256"

args=()
for spec in m96_unstr_tiles0024:0.26:pilot_m96_unstr_tiles0024_s1_003816 \
            m96_sbig_long:0.43:pilot_m96_sbig_long_s1_003396 \
            m64_struct_tiles0063:1.54:pilot_m64_struct_tiles0063_s1_003235 \
            m64_unstr_tiles0063:1.54:pilot_m64_unstr_tiles0063_s1_002207 \
            m96_struct_tiles0150:1.63:pilot_m96_struct_tiles0150_s1_002725 \
            m96_unstr_tiles0150:1.63:pilot_m96_unstr_tiles0150_s1_001009; do
  name=$(echo $spec | cut -d: -f1); dens=$(echo $spec | cut -d: -f2); dir=$(echo $spec | cut -d: -f3)
  args+=(--rung "${name}_${dens}pct:$PP/probes/$dir:$PP/activations/episodes/$dir/pool")
done
R=mt2_s64_unstr_tiles0023_s1_005000
args+=(--rung "m64_unstr_tiles0023_0.56pct:$W/sweep64/probes/$R:$W/sweep64/activations/episodes/$R/pool")

sbatch.tinyfat $P --job-name=matched_probe scripts/cluster/mt2_analysis_tinyfat.slurm matched_probe.py "${args[@]}"
