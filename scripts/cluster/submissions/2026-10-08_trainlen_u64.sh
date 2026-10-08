#!/bin/bash
# Training length on unstructured 64, seeds 1-3 (TinyFat, CPU; 8 October; results tree I.5.g). On B the long-lag codes
# peak while agents roam (updates 100-400) and fall back during the switch to a home routine (750-1,000); across maps
# at 2,000, roaming unstructured agents keep *less* long-lag memory than structured ones. The two associations point in
# opposite directions, so "what is remembered follows how the agent lives" is not one rule. This curve asks which story
# holds: a peak and fall without a routine -> memory forms generically early and is pruned; no peak -> the map shapes it
# from the start; a fall only once a routine appears -> the routine link gains support.
# Protocol of the B curve (2026-10-04_trajectory_checks.sh: 800-episode collections, position family at ages 8/16/32,
# path offsets and the main-water offset at 16/32 against frame buffers and the heading baseline), the matched refit of
# the B curve (matched_refit_3f98818: same targets, ages and bin edges, both modes) and the excursions of
# 2026-10-06_behaviour_curve.sh. Checkpoints as on B seeds 2-3; seed 1 also at 3,000 and 5,000, as on B seed 1.
# One cluster, so the probes, refits and excursions wait on their collections.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
RUNS=$W/runs
MLP=(--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3
     --mlp-weight-decays 0,1e-3,1e-2)
POS_INPUTS=c,obs,none,c+obs,c_shuffled+obs,path32_spawn
PATH_INPUTS=c,obs,obs_hist8,obs_hist16,none,c+obs_hist8,c_shuffled+obs_hist8,c+obs_hist16,c_shuffled+obs_hist16,path2,c+path2,c_shuffled+path2
CKPS="0 25 50 75 100 150 200 250 300 400 500 750 1000 1500 2000"
JOBS=$W/trainlen_u64_jobs_$V.txt; : > $JOBS
sub() {  # name dependency script args...; prints the job id
  local name=$1 dep=$2; shift 2
  local d=(); [[ -n "$dep" ]] && d=(--dependency=afterok:$dep)
  local j; j=$("${SB[@]}" "${d[@]}" --job-name=$name "$@"); echo "$name ${j%;*}" >> $JOBS; echo "${j%;*}"
}

for s in 1 2 3; do
  run=mt2_s64_unstr_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml; root=$W/trainlen_u64_s${s}_$V
  ckps=$CKPS; (( s == 1 )) && ckps="$CKPS 3000 5000"
  [[ -f $cfg ]] || { echo "ERROR: $cfg missing" >&2; exit 1; }
  mkdir -p $root/behaviour $root/refit
  cols=()
  for ckp in $ckps; do
    c6=$(printf %06d $ckp); ep=$root/activations/episodes/${run}_$c6/pool
    [[ -f $RUNS/$run/model_$c6.pt ]] || { echo "ERROR: $RUNS/$run/model_$c6.pt missing" >&2; exit 1; }
    [[ -e $root/activations/episodes/${run}_$c6 ]] && { echo "ERROR: $root already holds ${run}_$c6" >&2; exit 1; }
    col=$(sub tcu${s}_$ckp "" scripts/cluster/mt2_collect_tinyfat.slurm $run $ckp $RUNS $cfg $root 800 8 8,16,32,64 7 config 32)
    cols+=($col)
    for age in 8 16 32; do
      sub tpu${s}_${age}_$ckp $col scripts/cluster/mt2_probe_tinyfat.slurm episode_probes --episodes-dir $ep \
        --config-path $cfg --run-id $run --ckp $ckp --record-set fixed --fixed-age $age \
        --targets position,spawn_position,spawn_offset --inputs $POS_INPUTS --models ridge_coord --split-seed 0 \
        --refits 1 --queries-per-class 3 --query-dim 16 "${MLP[@]}" \
        --out-dir $root/probes/position/age_$age/${run}_$c6 >/dev/null
    done
    for age in 16 32; do
      sub tmu${s}_${age}_$ckp $col scripts/cluster/mt2_probe_tinyfat.slurm memory_probes --episodes-dir $ep \
        --config-path $cfg --run-id $run --ckp $ckp --record-set fixed --fixed-age $age \
        --targets past_offset_8,past_offset_16,home_water --inputs $PATH_INPUTS --models ridge --patch-radius 3 \
        --split-seed 0 --refits 1 --query-dim 16 "${MLP[@]}" --out-dir $root/probes/path/age_$age/${run}_$c6 >/dev/null
    done
    sub bcu${s}_$ckp $col scripts/cluster/mt2_probe_tinyfat.slurm behaviour --episodes-dir $ep --run-id $run --ckp $ckp \
      --design excursions --min-distance 4 --margin 2 --choice-every 2 --horizon 8 --low-level 40 --high-level 70 \
      --seed 0 --out-csv $root/behaviour/${run}_${c6}_excursions.csv >/dev/null
  done
  all=$(IFS=:; echo "${cols[*]}"); list=$(echo $ckps | tr ' ' ,)
  PATH_IN=c,obs_hist8,c+obs_hist8,c_shuffled+obs_hist8; SPAWN_IN=c,obs,c+obs,c_shuffled+obs
  for spec in "past_offset_8 16 2,5,8 $PATH_IN" "past_offset_16 32 2,5,8,12,20 $PATH_IN" "spawn_offset 32 4,8,12,20,30 $SPAWN_IN"; do
    read -r target age edges inputs <<< "$spec"
    sub rfu${s}_$target $all scripts/cluster/mt2_analysis_tinyfat.slurm matched_refit.py \
      --root $root/activations/episodes --run $run --checkpoints $list --config-path $cfg --target $target \
      --fixed-age $age --edges $edges --inputs $inputs --split-seed 0 --seed 0 \
      --out-csv $root/refit/u64_s${s}_${target}_age$age.csv >/dev/null
  done
done
echo "submitted $(wc -l < $JOBS) jobs (list: $JOBS): trainlen_u64_s{1,2,3}_$V (collections, probes, excursions, refits)"
