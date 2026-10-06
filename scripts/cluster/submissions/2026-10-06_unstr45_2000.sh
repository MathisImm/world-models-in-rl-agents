#!/bin/bash
# Unstructured 45 at update 2,000, seeds 1-5 (TinyFat, CPU; 6 October; results tree I.1.h). The structure effect -
# weaker long-lag path and homing codes on unstructured maps - holds at every density of the sweep (5,000, seed 1) and
# on the five seeds of the 64-tile pair at 2,000, also at matched trip length. Unstructured 45 is the partner of the
# structured-45 neighbour, so a second density gets five seeds. Per seed: a standard collection (2,400 episodes, 32
# frames, fixed ages) and the Act 1 battery. Then the distance-matched refit across all 20 networks (B, s45, u64, u45),
# and the excursion analysis on every map at 2,000 (B from the seed pools, s45 and u64 from trained2000, u45 here) to
# describe how behaviour differs between the maps.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; T2=$W/u45_2000_$V; PR=$W/probe_round_u45_2000_$V; BE=$W/behaviour_maps2000_$V; RF=$W/refit_maps2000_u45_$V
mkdir -p $PR $BE $RF
MLP="--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"
POS_IN=c,obs,none,c+obs,c_shuffled+obs,path32_spawn
BUF=obs_hist8,c+obs_hist8,c_shuffled+obs_hist8,obs_hist16,c+obs_hist16,c_shuffled+obs_hist16,obs_hist32,c+obs_hist32,c_shuffled+obs_hist32
PRB=scripts/cluster/mt2_probe_tinyfat.slurm; ANA=scripts/cluster/mt2_analysis_tinyfat.slurm
sub() {   # name dependency script args...; prints the job id
  local name=$1 dep=$2; shift 2
  local d=(); [[ -n "$dep" ]] && d=(--dependency=afterok:$dep)
  local j; j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 "${d[@]}" --job-name=$name "$@")
  echo "${j%;*}"
}
excursions() {  # name dependency pool run
  sub $1 "$2" $PRB behaviour --episodes-dir $3 --run-id $4 --ckp 2000 --design excursions --min-distance 4 --margin 2 \
    --choice-every 2 --horizon 8 --low-level 40 --high-level 70 --seed 0 --out-csv $BE/${4}_002000_excursions.csv >/dev/null
}
n=0; cols=()
for s in 1 2 3 4 5; do
  run=mt2_s64_unstr_tiles0045_s$s; cfg=configs/mt2/sweep64/$run.yaml; ep=$T2/activations/episodes/${run}_002000/pool
  [[ -f $RUNS/$run/model_002000.pt && -f $cfg ]] || { echo "ERROR: checkpoint or config missing for $run" >&2; exit 1; }
  col=$(sub col_u45s$s "" scripts/cluster/mt2_collect_tinyfat.slurm $run 2000 $RUNS $cfg $T2 2400 8 8,16,24,31,32,64,128,256 7 config 32)
  cols+=($col)
  for age in 8 16 32 64; do
    sub tp${age}_u45s$s "$col" $PRB episode_probes --episodes-dir $ep --config-path $cfg --run-id $run --ckp 2000 \
      --record-set fixed --fixed-age $age --targets position,spawn_position,spawn_offset --inputs $POS_IN \
      --split-seed 0 --queries-per-class 3 --query-dim 16 --models ridge_coord --refits 1 $MLP \
      --out-dir $PR/position/age_$age/${run}_002000 >/dev/null
  done
  for age in 16 32 64; do
    t=past_offset_8,past_offset_16,nearest_water,nearest_foliage
    (( age >= 32 )) && t=$t,past_offset_32
    sub tm${age}_u45s$s "$col" $PRB memory_probes --episodes-dir $ep --config-path $cfg --run-id $run --ckp 2000 \
      --record-set fixed --fixed-age $age --targets $t --inputs c,obs,none,$BUF --models ridge --patch-radius 3 \
      --split-seed 0 --refits 1 --query-dim 16 $MLP --out-dir $PR/memory/age_$age/${run}_002000 >/dev/null
  done
  excursions exc_u45s$s "$col" $ep $run
  n=$((n + 9))
done
for s in 1 2 3 4 5; do
  for spec in "B $W/seeds2000_509ef6e mt2_s64_structds_tiles0064" "s45 $W/trained2000_fa99519 mt2_s64_structds_tiles0045" \
              "u64 $W/trained2000_fa99519 mt2_s64_unstr_tiles0064"; do
    read -r tag dir map <<< "$spec"
    ep=$dir/activations/episodes/${map}_s${s}_002000/pool
    [[ -d $ep ]] || { echo "ERROR: $ep missing" >&2; exit 1; }
    excursions exc_${tag}s$s "" $ep ${map}_s$s
    n=$((n + 1))
  done
done
P=()
for s in 1 2 3 4 5; do
  P+=(--pool B_s$s=$W/seeds2000_509ef6e/activations/episodes/mt2_s64_structds_tiles0064_s${s}_002000/pool)
  P+=(--pool s45_s$s=$W/trained2000_fa99519/activations/episodes/mt2_s64_structds_tiles0045_s${s}_002000/pool)
  P+=(--pool u64_s$s=$W/trained2000_fa99519/activations/episodes/mt2_s64_unstr_tiles0064_s${s}_002000/pool)
  P+=(--pool u45_s$s=$T2/activations/episodes/mt2_s64_unstr_tiles0045_s${s}_002000/pool)
done
dep=$(IFS=:; echo "${cols[*]}")
cfg=configs/mt2/sweep64/mt2_s64_structds_tiles0064_s1.yaml
PATH_IN=c,obs_hist8,c+obs_hist8,c_shuffled+obs_hist8; SPAWN_IN=c,obs,c+obs,c_shuffled+obs
for spec in "past_offset_8 1,2,4,6,8 $PATH_IN" "past_offset_16 2,5,8,12,16 $PATH_IN" "spawn_offset 5,10,20,30 $SPAWN_IN"; do
  read -r target edges inputs <<< "$spec"
  for age in 32 64; do
    sub rm_${target}_$age "$dep" $ANA matched_refit.py "${P[@]}" --config-path $cfg --target $target --fixed-age $age \
      --edges $edges --inputs $inputs --split-seed 0 --seed 0 --out-csv $RF/${target}_age$age.csv >/dev/null
    n=$((n + 1))
  done
done
echo "submitted $n jobs: pools $T2, probes $PR, behaviour $BE, refit $RF"
