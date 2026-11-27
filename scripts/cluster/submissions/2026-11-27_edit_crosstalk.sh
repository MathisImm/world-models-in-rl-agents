#!/bin/bash
# Edit cross-talk for the supplementary table (paper_todo 24; Mathis, 27 Nov): on the c read-outs the Fig. 3 edits steer
# along (seeds2000_509ef6e, structured 64, seeds 1-5 at update 2,000), how far a one-unit edit of the main-water offset or
# of the path moves the decoded path, main water, nearest foliage and spawn offsets (both axes), and the principal cosines
# between the main-water, path and position edit directions (position only as cosines: it is in cells, the offsets in
# tiles). The nearest water is left out, as in the paper. Rerun the same day (b291cb8 had three cosine pairs): the
# principal cosines for all ten pairs of the five read-outs. One job on Woody (numpy on five read-out files; seconds).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
OUT=$W/edit_crosstalk_$V
[[ ! -e $OUT/submitted_jobs.txt ]] || { echo "ERROR: $OUT already submitted" >&2; exit 1; }
RO=()
for s in 1 2 3 4 5; do
  f=$W/seeds2000_509ef6e/readouts/mt2_s64_structds_tiles0064_s${s}_readout_c.npz
  [[ -f $f ]] || { echo "ERROR: $f missing" >&2; exit 1; }
  RO+=("$f")
done
mkdir -p "$OUT"; : > "$OUT/submitted_jobs.txt"
j=$(sbatch --parsable --cpus-per-task=4 --time=00:30:00 --job-name=xtalk scripts/cluster/mt2_analysis_tinyfat.slurm \
  edit_crosstalk.py "${RO[@]}" \
  --pairs home_water:past_offset_8,home_water:nearest_foliage,home_water:spawn_offset,past_offset_8:home_water,past_offset_8:nearest_foliage,past_offset_8:spawn_offset \
  --cosine-pairs home_water:past_offset_8,home_water:position,home_water:nearest_foliage,home_water:spawn_offset,past_offset_8:position,past_offset_8:nearest_foliage,past_offset_8:spawn_offset,position:nearest_foliage,position:spawn_offset,nearest_foliage:spawn_offset \
  --out-csv "$OUT/edit_crosstalk.csv")
echo "xtalk ${j%;*} woody" >> "$OUT/submitted_jobs.txt"
echo "submitted 1 job -> $OUT"
