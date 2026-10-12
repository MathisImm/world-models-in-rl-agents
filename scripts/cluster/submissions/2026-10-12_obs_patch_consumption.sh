#!/bin/bash
# The observation patch again, with drinking and eating logged per follow step (water_gain_k, food_gain_k; intervene.py
# from 18c7091), so Fig. 4b can show consumption within the 8 patched steps against the noop replay of the same event,
# not only "drank at any point in the 16 followed steps" (TinyFat, CPU; 12 October; results tree III.2.d/e).
#   1. Cancels the observation-patch jobs (op_*) of 2026-10-12_obs_patch_training_maps.sh (obs_training_maps_1075982),
#      all still pending when this was written; stops if any of them has started, so no half-logged run is mixed in.
#      Its read-out jobs (roc_ob_*) are kept and reused.
#   2. Resubmits that run unchanged except for the code: four maps, seeds 1-3, updates 25-2,000 (Fig. 4d).
#   3. Reruns the trained structured-64 agents at 2,000, five seeds, with the protocol and collection seeds of
#      2026-10-05_trained_2000.sh (obs_patch; base 3000 + 100 s, +41 fed, +42 thirsty) (Fig. 4b).
# Two parts (Woody had 32 idle 4-core nodes and an empty queue): `tinyfat` (on the TinyFat frontend) does 1-3, submits
# the jobs that wait for a TinyFat read-out job to TinyFat and writes every job without a dependency to
# $IV/woody_specs.txt; `woody` (on the Woody frontend, afterwards) submits those specs there. The split is fixed by the
# tinyfat part, so a read-out that finishes in between cannot send a job to both clusters or to neither. The job
# script runs unchanged on Woody (4 CPUs, 16 GB fit its kl/sl nodes).
set -euo pipefail
PART=${1:?usage: $0 tinyfat|woody}
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
if [[ $PART == woody ]]; then
  V=$(git rev-parse --short HEAD); IV=$W/interventions/obs_consumption_$V; SPECS=$IV/woody_specs.txt
  [[ -f $SPECS ]] || { echo "ERROR: $SPECS missing: run the tinyfat part first, on the same commit" >&2; exit 1; }
  [[ ! -s $IV/woody_jobs.txt ]] || { echo "ERROR: $IV/woody_jobs.txt exists: already submitted" >&2; exit 1; }
  n=0
  while read -r name args; do
    j=$(sbatch --parsable --job-name=$name $args); echo "$name ${j%;*} woody" >> "$IV/woody_jobs.txt"; n=$((n + 1))
  done < "$SPECS"
  echo "submitted $n jobs on Woody -> $IV"; exit 0
fi
[[ $PART == tinyfat ]] || { echo "ERROR: part must be tinyfat or woody" >&2; exit 2; }
OLD=$W/interventions/obs_training_maps_1075982; OLDJ=$OLD/submitted_jobs.txt; OLDRO=$W/obs_training_maps_1075982/readouts
[[ -f $OLDJ ]] || { echo "ERROR: $OLDJ missing" >&2; exit 1; }
ops=$(awk '$1 ~ /^op_/ {print $2}' "$OLDJ")
[[ -n $ops ]] || { echo "ERROR: no op_ jobs in $OLDJ" >&2; exit 1; }
all_pending() {   # every op_ job of the old run still queued and pending, or stop
  local started gone
  started=$(squeue.tinyfat -h -j "$(echo $ops | tr ' ' ',')" -o "%i %T" | awk '$2 != "PENDING"')
  gone=$(( $(echo $ops | wc -w) - $(squeue.tinyfat -h -j "$(echo $ops | tr ' ' ',')" -o "%i" | wc -l) ))
  if [[ -n $started || $gone -ne 0 ]]; then
    echo "ERROR: op_ jobs of $OLD have started or finished ($gone no longer queued): $started" >&2; exit 1
  fi
}
all_pending

git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
git merge-base --is-ancestor 18c7091 HEAD || { echo "ERROR: checkout lacks 18c7091 (per-step consumption)" >&2; exit 1; }
RUNS=$W/runs; IV=$W/interventions/obs_consumption_$V; UT=$W/use_training_maps_cf25f6a/readouts
UTJ=$W/interventions/use_training_maps_cf25f6a/submitted_jobs.txt; S5=$W/seeds2000_509ef6e/readouts
[[ -f $UTJ ]] || { echo "ERROR: $UTJ missing" >&2; exit 1; }
mkdir -p "$IV"
[[ ! -e $IV/submitted_jobs.txt ]] || { echo "ERROR: $IV already submitted" >&2; exit 1; }
JOBS=$IV/submitted_jobs.txt; SPECS=$IV/woody_specs.txt; PLAN=$IV/tinyfat_plan.txt; : > "$SPECS"; : > "$PLAN"
IVS=scripts/cluster/mt2_intervene_tinyfat.slurm
sub() {   # name dependency script args...: planned for TinyFat when it waits for a read-out job, else for Woody
  local name=$1 dep=$2; shift 2
  if [[ -z "$dep" ]]; then echo "$name $*" >> "$SPECS"; else echo "$name $dep $*" >> "$PLAN"; fi
}
obs() {   # tag run cfg ckp readout dep seed-fed seed-thirsty
  local c6; c6=$(printf %06d $4)
  sub op_$1_fed "$6" $IVS --experiment obs_patch --needs fed --patch-value 10 --patch-steps 8 --follow-steps 16 \
    --episodes 1500 --intervene-prob 0.1 --collection-seed $7 --run-id $2 --ckp $4 --config-path $3 --runs-dir $RUNS \
    --debug --readout $5 --out-csv $IV/${2}_${c6}_obs_fed_shown10.csv >/dev/null
  sub op_$1_thirsty "$6" $IVS --experiment obs_patch --needs thirsty --patch-value 95 --patch-steps 8 --follow-steps 16 \
    --episodes 2000 --intervene-prob 0.3 --collection-seed $8 --run-id $2 --ckp $4 --config-path $3 --runs-dir $RUNS \
    --debug --readout $5 --out-csv $IV/${2}_${c6}_obs_thirsty_shown95.csv >/dev/null
}
n=0
# trained structured 64 at 2,000, five seeds (Fig. 4b; also the 2,000 point of Fig. 4d for seeds 1-3)
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml; ro=$S5/${run}_readout_c.npz
  base=$((3000 + 100 * s))
  [[ -f $RUNS/$run/model_002000.pt && -f $cfg && -f $ro ]] || { echo "ERROR: checkpoint, config or read-out missing for $run" >&2; exit 1; }
  obs B${s}_2000 $run $cfg 2000 $ro "" $((base + 41)) $((base + 42)); n=$((n + 2))
done
# over training on four maps, seeds 1-3 (Fig. 4d): the run of 2026-10-12_obs_patch_training_maps.sh
for spec in "B structds_tiles0064 25,50,100,200,400,1000" "s45 structds_tiles0045 25,50,100,200,400,1000,2000" \
            "u64 unstr_tiles0064 25,50,100,200,400,1000,2000" "u45 unstr_tiles0045 25,50,100,200,400,1000,2000"; do
  read -r tag map ckps <<< "$spec"
  for s in 1 2 3; do
    run=mt2_s64_${map}_s$s; cfg=configs/mt2/sweep64/$run.yaml
    for ckp in ${ckps//,/ }; do
      c6=$(printf %06d $ckp); dep=""
      [[ -f $RUNS/$run/model_$c6.pt && -f $cfg ]] || { echo "ERROR: checkpoint or config missing for $run at $ckp" >&2; exit 1; }
      if (( ckp == 2000 )); then
        if [[ $tag != u45 && $s == 1 ]]; then ro=$W/trained2000_fa99519/readouts/${run}_readout_c.npz
        else ro=$W/neighbours_use_a778386/readouts/${run}_readout_c.npz; fi
        [[ -f $ro ]] || { echo "ERROR: $ro missing" >&2; exit 1; }
      elif [[ $tag == B && $ckp -ge 200 ]]; then   # read-outs fitted by the cancelled run's roc_ob_ jobs
        ro=$OLDRO/${run}_${c6}_readout_c.npz
        if [[ ! -f $ro ]]; then
          dep=$(awk -v j="roc_ob_${tag}s${s}_$ckp" '$1 == j {print $2}' "$OLDJ")
          [[ -n $dep ]] || { echo "ERROR: no read-out job roc_ob_${tag}s${s}_$ckp in $OLDJ" >&2; exit 1; }
        fi
      else
        ro=$UT/${run}_${c6}_readout_c.npz
        if [[ ! -f $ro ]]; then
          dep=$(awk -v j="roc_${tag}s${s}_$ckp" '$1 == j {print $2}' "$UTJ")
          [[ -n $dep ]] || { echo "ERROR: no read-out job roc_${tag}s${s}_$ckp in $UTJ" >&2; exit 1; }
        fi
      fi
      obs ${tag}s${s}_${ckp} $run $cfg $ckp $ro "$dep" $((8000 + 10 * s + 1)) $((8000 + 10 * s + 2)); n=$((n + 2))
    done
  done
done
# every job checked and planned: only now cancel the old op_ jobs and submit the TinyFat part
all_pending
scancel.tinyfat $ops
echo "cancelled $(echo $ops | wc -w) pending op_ jobs of $OLD"
: > "$JOBS"
while read -r name dep args; do
  j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 --dependency=afterok:$dep --job-name=$name $args)
  echo "$name ${j%;*} tinyfat" >> "$JOBS"
done < "$PLAN"
echo "$n jobs: $(wc -l < "$JOBS") submitted to TinyFat, $(wc -l < "$SPECS") left for the woody part -> $IV"
