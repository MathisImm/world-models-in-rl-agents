#!/bin/bash
# Retention over training on the networks of Fig. 2d (12 October; results tree R.11): whether a needy body holds memory
# more strongly as soon as the memory exists, on every map - the bottom-row partner of Fig. 4c, next to the observation
# patch over training (2026-10-12_obs_patch_consumption.sh) on the same grid: four maps, seeds 1-3, updates 25, 50,
# 100, 200, 400, 1,000 and 2,000. Design of 2026-10-05_retention_seeds.sh (age 16, horizons 1-16, percentile levels),
# targets the main water (as Figs 2b, 4a and 4c) and the three other memories of Fig. 4c, with the nearest water for
# the supplement. Pools: the training-curve pools of every checkpoint, 2,000 included, so the curve is one protocol.
# Read-outs on c: those of the observation patch over training (the same files, waiting for the same jobs).
# Two parts, as 2026-10-12_obs_patch_consumption.sh: `tinyfat` (on the TinyFat frontend) submits the jobs whose read-out
# is still being fitted there, with a dependency on that job, and writes every job whose read-out exists to
# $OUT/woody_specs.txt; `woody` (on the Woody frontend, afterwards, same commit) submits those (4 CPUs: Woody's nodes).
set -euo pipefail
PART=${1:?usage: $0 tinyfat|woody}
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
if [[ $PART == woody ]]; then
  V=$(git rev-parse --short HEAD); OUT=$W/retention_training_maps_$V; SPECS=$OUT/woody_specs.txt
  [[ -f $SPECS ]] || { echo "ERROR: $SPECS missing: run the tinyfat part first, on the same commit" >&2; exit 1; }
  [[ ! -s $OUT/woody_jobs.txt ]] || { echo "ERROR: $OUT/woody_jobs.txt exists: already submitted" >&2; exit 1; }
  n=0
  while read -r name args; do
    j=$(sbatch --parsable --cpus-per-task=4 --job-name=$name $args); echo "$name ${j%;*} woody" >> "$OUT/woody_jobs.txt"
    n=$((n + 1))
  done < "$SPECS"
  echo "submitted $n jobs on Woody -> $OUT"; exit 0
fi
[[ $PART == tinyfat ]] || { echo "ERROR: part must be tinyfat or woody" >&2; exit 2; }
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
RUNS=$W/runs; OUT=$W/retention_training_maps_$V; S5=$W/seeds2000_509ef6e/readouts
UT=$W/use_training_maps_cf25f6a/readouts; UTJ=$W/interventions/use_training_maps_cf25f6a/submitted_jobs.txt
OBR=$W/obs_training_maps_1075982/readouts; OBJ=$W/interventions/obs_training_maps_1075982/submitted_jobs.txt
for f in $UTJ $OBJ; do [[ -f $f ]] || { echo "ERROR: $f missing" >&2; exit 1; }; done
[[ ! -e $OUT/tinyfat_jobs.txt ]] || { echo "ERROR: $OUT already submitted" >&2; exit 1; }
mkdir -p "$OUT"
SPECS=$OUT/woody_specs.txt; PLAN=$OUT/tinyfat_plan.txt; : > "$SPECS"; : > "$PLAN"
AN=scripts/cluster/mt2_analysis_tinyfat.slurm
TARGETS=home_water,nearest_water,nearest_foliage,past_offset_8,position
root_of() {   # the training-curve pools (as 2026-10-12_obs_patch_training_maps.sh)
  case $1 in
    B)   if (( $2 == 1 )); then echo $W/trainlen_B_dba2c7b; else echo $W/trainlen_B_s$2_71652ec; fi ;;
    s45) echo $W/trainlen_s45_s$2_6e21b70 ;;
    u64) echo $W/trainlen_u64_s$2_f9d5585 ;;
    u45) echo $W/trainlen_u45_s$2_ed2d0d5 ;;
  esac
}
job_of() {   # job-name jobs-file: the read-out job's id, or stop
  local j; j=$(awk -v j="$1" '$1 == j {print $2}' "$2")
  [[ -n $j ]] || { echo "ERROR: no read-out job $1 in $2" >&2; exit 1; }
  echo "$j"
}
n=0
for spec in "B structds_tiles0064" "s45 structds_tiles0045" "u64 unstr_tiles0064" "u45 unstr_tiles0045"; do
  read -r tag map <<< "$spec"
  for s in 1 2 3; do
    run=mt2_s64_${map}_s$s
    for ckp in 25 50 100 200 400 1000 2000; do
      c6=$(printf %06d $ckp); dep=""; ep=$(root_of $tag $s)/activations/episodes/${run}_$c6/pool
      [[ -d $ep && -f $RUNS/$run/model_$c6.pt ]] || { echo "ERROR: pool or checkpoint missing for $run at $ckp" >&2; exit 1; }
      if (( ckp == 2000 )); then
        if [[ $tag == B ]]; then ro=$S5/${run}_readout_c.npz
        elif [[ $tag != u45 && $s == 1 ]]; then ro=$W/trained2000_fa99519/readouts/${run}_readout_c.npz
        else ro=$W/neighbours_use_a778386/readouts/${run}_readout_c.npz; fi
        [[ -f $ro ]] || { echo "ERROR: $ro missing" >&2; exit 1; }
      elif [[ $tag == B && $ckp -ge 200 ]]; then
        ro=$OBR/${run}_${c6}_readout_c.npz; [[ -f $ro ]] || dep=$(job_of roc_ob_${tag}s${s}_$ckp "$OBJ")
      else
        ro=$UT/${run}_${c6}_readout_c.npz; [[ -f $ro ]] || dep=$(job_of roc_${tag}s${s}_$ckp "$UTJ")
      fi
      args="$AN retention_replay.py --episodes-dir $ep --checkpoint $RUNS/$run/model_$c6.pt --readout $ro \
--targets $TARGETS --fixed-age 16 --horizons 1,4,8,16 --out-csv $OUT/${run}_${c6}_age16.csv"
      if [[ -z $dep ]]; then echo "rt_${tag}s${s}_$ckp $args" >> "$SPECS"; else echo "rt_${tag}s${s}_$ckp $dep $args" >> "$PLAN"; fi
      n=$((n + 1))
    done
  done
done
: > "$OUT/tinyfat_jobs.txt"
while read -r name dep args; do
  j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --dependency=afterok:$dep --job-name=$name $args)
  echo "$name ${j%;*} tinyfat" >> "$OUT/tinyfat_jobs.txt"
done < "$PLAN"
echo "$n jobs: $(wc -l < "$OUT/tinyfat_jobs.txt") submitted to TinyFat, $(wc -l < "$SPECS") left for the woody part -> $OUT"
