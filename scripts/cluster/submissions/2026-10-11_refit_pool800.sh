#!/bin/bash
# Does sample size explain why Fig. 2e's age-16 points sit about 0.02 above Fig. 2d's update-2,000 points (TinyFat, CPU;
# 11 October; results tree I.1.g)? d reads the training collections (800 episodes per checkpoint), e the update-2,000
# pools (2,400 episodes; same collection seed, so their first 800 episodes are the same draws). Here e's per-bin refit is
# repeated on the first 800 episodes of each pool, for the networks d shows (structured 64, structured 45 and
# unstructured 64, seeds 1-3): if the gains drop to d's level, the gap is the probe's training-set size. The subsets are
# directories of symbolic links to episode_000000-000799 with a copy of the collection metadata whose "episodes" is
# 800 (and "subset_of" names the source); the source pools are not touched.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SUB=$W/pool800_$V; OUT=$W/refit_pool800_$V; mkdir -p "$SUB" "$OUT"
P=()
for spec in "B structds_tiles0064 $W/seeds2000_509ef6e" "s45 structds_tiles0045 $W/trained2000_fa99519" \
            "u64 unstr_tiles0064 $W/trained2000_fa99519"; do
  read -r tag map root <<< "$spec"
  for s in 1 2 3; do
    run=mt2_s64_${map}_s$s; src=$root/activations/episodes/${run}_002000/pool; dst=$SUB/${run}_002000/pool
    [[ -d $src ]] || { echo "ERROR: $src missing" >&2; exit 1; }
    mkdir -p "$dst"
    for i in $(seq 0 799); do f=$(printf "episode_%06d.pt" $i); [[ -f $src/$f ]] || { echo "ERROR: $src/$f missing" >&2; exit 1; }; ln -sf "$src/$f" "$dst/$f"; done
    python3 - "$src" "$dst" <<'PY'
import json, sys
src, dst = sys.argv[1:]
m = json.load(open(f"{src}/collection_meta_episodes_v3.json"))
if m["episodes"] < 800:
    raise SystemExit(f"{src}: only {m['episodes']} episodes")
m["episodes"] = 800
m["subset_of"] = src
json.dump(m, open(f"{dst}/collection_meta_episodes_v3.json", "w"), indent=1)
PY
    P+=(--pool ${tag}_s$s=$dst)
  done
done
cfg=configs/mt2/sweep64/mt2_s64_structds_tiles0064_s1.yaml
sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --job-name=rp800 scripts/cluster/mt2_analysis_tinyfat.slurm \
  matched_refit.py "${P[@]}" --config-path $cfg --target past_offset_8 --fixed-age 16 --edges 2,5,8 \
  --inputs c,obs_hist8,c+obs_hist8,c_shuffled+obs_hist8 --split-seed 0 --seed 0 --out-csv $OUT/past_offset_8_age16.csv
echo "subsets -> $SUB, refit -> $OUT"
