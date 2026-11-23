#!/bin/bash
# What the state integrates its displacement from, extended (18 November; paper_todo 21, results tree I.3.p). The
# first run (path_integration_source_57cf15a, structured 64 seeds 1-5) found the decoded offsets following the real move
# where the view shifts and the favoured move where it does not. The extended script adds: the view flag read from the
# observation itself (depleted foliage and other agents in view count), every coefficient as a share of the update on
# steps where the favoured move was taken, a split by how firmly the move was favoured, the expected move, a
# permutation null, an intercept per coordinate in every fit (the first run had none), and whether a move integrated
# without happening is carried over the next 2, 4 and 8 steps. All four map types at update 2,000, seeds 1-5, each on
# the pool its c read-out was fitted on: structured 64 seeds2000_509ef6e; structured 45 and unstructured 64
# trained2000_fa99519 (read-outs: seed 1 there, seeds 2-5 neighbours_use_a778386); unstructured 45 u45_2000_6dae119
# (read-outs neighbours_use_a778386). TinyFat.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
OUT=$W/path_integration_source_ext_$V
[[ ! -e $OUT/submitted_jobs.txt ]] || { echo "ERROR: $OUT already submitted" >&2; exit 1; }
pool_and_readout() {  # tag run -> "pool readout"
  case $1 in
    B)       echo "$W/seeds2000_509ef6e/activations/episodes/${2}_002000/pool $W/seeds2000_509ef6e/readouts/${2}_readout_c.npz" ;;
    s45|u64) local ro=$W/neighbours_use_a778386/readouts/${2}_readout_c.npz
             [[ $2 == *_s1 ]] && ro=$W/trained2000_fa99519/readouts/${2}_readout_c.npz
             echo "$W/trained2000_fa99519/activations/episodes/${2}_002000/pool $ro" ;;
    u45)     echo "$W/u45_2000_6dae119/activations/episodes/${2}_002000/pool $W/neighbours_use_a778386/readouts/${2}_readout_c.npz" ;;
  esac
}
SPECS=("B structds_tiles0064" "s45 structds_tiles0045" "u64 unstr_tiles0064" "u45 unstr_tiles0045")
# every input checked before any job is submitted
for spec in "${SPECS[@]}"; do
  read -r tag map <<< "$spec"
  for s in 1 2 3 4 5; do
    run=mt2_s64_${map}_s$s; read -r ep ro <<< "$(pool_and_readout $tag $run)"
    [[ -d $ep && -f $ro && -f $W/runs/$run/model_002000.pt ]] || { echo "ERROR: pool, read-out or checkpoint missing for $run" >&2; exit 1; }
  done
done
mkdir -p "$OUT"; : > "$OUT/submitted_jobs.txt"
n=0
for spec in "${SPECS[@]}"; do
  read -r tag map <<< "$spec"
  for s in 1 2 3 4 5; do
    run=mt2_s64_${map}_s$s; read -r ep ro <<< "$(pool_and_readout $tag $run)"
    j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=pisx_${tag}s$s \
      scripts/cluster/mt2_analysis_tinyfat.slurm path_integration_source.py --episodes-dir $ep \
      --checkpoint $W/runs/$run/model_002000.pt --readout $ro --out-csv $OUT/${run}_002000.csv)
    echo "pisx_${tag}s$s ${j%;*}" >> "$OUT/submitted_jobs.txt"; n=$((n + 1))
  done
done
echo "submitted $n jobs -> $OUT"
