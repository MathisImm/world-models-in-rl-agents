#!/bin/bash
# The random-walk and shortest-path references for the returns at update 2,000, as CSVs (Woody, 4 CPUs; 13 October;
# results tree I.4.b, I.4.c). The text's "a random walk returns 2.2 %" came from one job's printout on seed 1 at 5,000
# (2026-10-05_retrace_null_B.sh); every reported number now needs a CSV, so the reference runs on the trips the paper
# reports: the five structured-64 seeds at 2,000 (excursions behaviour_maps2000_6dae119, pools seeds2000_509ef6e) and
# the five memoryless seeds (excursions and pools of act1_controls_73fe140, nomem2000_73fe140). Same settings as the
# 5 October job (20 walks per trip, at most 4,000 returned trips, seed 0).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
OUT=$W/retrace_null_2000_$V; mkdir -p "$OUT"
[[ ! -e $OUT/submitted_jobs.txt ]] || { echo "ERROR: $OUT already submitted" >&2; exit 1; }
: > "$OUT/submitted_jobs.txt"
for s in 1 2 3 4 5; do
  for spec in "B structds_tiles0064 seeds2000_509ef6e behaviour_maps2000_6dae119" \
              "nm structds_tiles0064_nomem nomem2000_73fe140 act1_controls_73fe140"; do
    read -r tag map pools trips <<< "$spec"
    run=mt2_s64_${map}_s$s; ep=$W/$pools/activations/episodes/${run}_002000/pool; tr=$W/$trips/${run}_002000_excursions_trips.csv
    [[ -d $ep && -f $tr ]] || { echo "ERROR: pool or trips missing for $run" >&2; exit 1; }
    j=$(sbatch --parsable --cpus-per-task=4 --job-name=rn_${tag}$s scripts/cluster/mt2_analysis_tinyfat.slurm \
      retrace_null.py --episodes-dir "$ep" --trips "$tr" --out-csv "$OUT/${run}_002000_retrace_null.csv")
    echo "rn_${tag}$s ${j%;*} woody" >> "$OUT/submitted_jobs.txt"
  done
done
echo "submitted $(wc -l < "$OUT/submitted_jobs.txt") jobs on Woody -> $OUT"
