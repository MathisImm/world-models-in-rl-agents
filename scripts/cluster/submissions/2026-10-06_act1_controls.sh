#!/bin/bash
# Act 1 controls and replications on the trained agents (TinyFat, CPU; 6 October; results tree I.4.c, I.3, I.4.e,
# III.4.b). All at update 2,000 against B seeds 1-5:
#   * the memoryless control (I.4.c): its five seeds, each collected to the standard and given the Act 1 battery
#     (on a state reset every step the probes measure what one step carries - a floor) and the excursion analysis;
#   * spawn against home on the five B seeds (I.3): the fixed-age spawn_position predictions split by how far home lies
#     from spawn, ages 32 and 64;
#   * on the five B seeds, once their excursions exist (behaviour_maps2000_6dae119, 2026-10-06_unstr45_2000.sh):
#     the return state in c (return_direction.py, I.4.e) and turn anticipation with the behaviour-only turn model
#     (turn_anticipation.py, I.4.e and III.4.b).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; S5=$W/seeds2000_509ef6e; NM=$W/nomem2000_$V; PR=$W/probe_round_nomem2000_$V; BE=$W/behaviour_maps2000_6dae119
AN=$W/act1_controls_$V
mkdir -p $PR $AN/spawn_home $AN/return_state $AN/turn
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
n=0
# --- the memoryless control -----------------------------------------------------------------------------------
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_nomem_s$s; cfg=configs/mt2/sweep64/$run.yaml; ep=$NM/activations/episodes/${run}_002000/pool
  [[ -f $RUNS/$run/model_002000.pt && -f $cfg ]] || { echo "ERROR: checkpoint or config missing for $run" >&2; exit 1; }
  col=$(sub col_nm$s "" scripts/cluster/mt2_collect_tinyfat.slurm $run 2000 $RUNS $cfg $NM 2400 8 8,16,24,31,32,64,128,256 7 config 32)
  for age in 8 16 32 64; do
    sub tp${age}_nm$s "$col" $PRB episode_probes --episodes-dir $ep --config-path $cfg --run-id $run --ckp 2000 \
      --record-set fixed --fixed-age $age --targets position,spawn_position,spawn_offset --inputs $POS_IN \
      --split-seed 0 --queries-per-class 3 --query-dim 16 --models ridge_coord --refits 1 $MLP \
      --out-dir $PR/position/age_$age/${run}_002000 >/dev/null
  done
  for age in 16 32 64; do
    t=past_offset_8,past_offset_16,nearest_water,nearest_foliage
    (( age >= 32 )) && t=$t,past_offset_32
    sub tm${age}_nm$s "$col" $PRB memory_probes --episodes-dir $ep --config-path $cfg --run-id $run --ckp 2000 \
      --record-set fixed --fixed-age $age --targets $t --inputs c,obs,none,$BUF --models ridge --patch-radius 3 \
      --split-seed 0 --refits 1 --query-dim 16 $MLP --out-dir $PR/memory/age_$age/${run}_002000 >/dev/null
  done
  sub exc_nm$s "$col" $PRB behaviour --episodes-dir $ep --run-id $run --ckp 2000 --design excursions --min-distance 4 \
    --margin 2 --choice-every 2 --horizon 8 --low-level 40 --high-level 70 --seed 0 \
    --out-csv $AN/${run}_002000_excursions.csv >/dev/null
  n=$((n + 9))
done
# --- spawn against home, and the return state and turn anticipation, on the five B seeds ----------------------
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml; ep=$S5/activations/episodes/${run}_002000/pool
  [[ -d $ep ]] || { echo "ERROR: $ep missing" >&2; exit 1; }
  for age in 32 64; do
    pred=$W/probe_round2000_fa99519/position/age_$age/${run}_002000
    [[ -f $pred/pred_fixed${age}_spawn_position_c+obs_ridge_coord_split0_refit0.npz ]] || { echo "ERROR: predictions missing in $pred" >&2; exit 1; }
    sub sh${age}_B$s "" $ANA spawn_vs_home.py --episodes-dir $ep --pred-dir $pred --fixed-age $age --model ridge_coord \
      --out-csv $AN/spawn_home/${run}_002000_age$age.csv >/dev/null
    n=$((n + 1))
  done
  exc=$(squeue.tinyfat -u $USER -h -n exc_Bs$s -o %i | head -1)
  trips=$BE/${run}_002000_excursions_trips.csv
  if [[ -z "$exc" && ! -f $trips ]]; then echo "ERROR: no excursion job or trips file for $run" >&2; exit 1; fi
  sub rd_B$s "$exc" $ANA return_direction.py --episodes-dir $ep --trips $trips --checkpoint $RUNS/$run/model_002000.pt \
    --config-path $cfg --cells distance_water_age --split-seed 0 --draws 200 --seed 0 \
    --out-dir $AN/return_state/${run}_002000 >/dev/null
  sub ta_B$s "$exc" $ANA turn_anticipation.py --episodes-dir $ep --trips $trips --config-path $cfg \
    --inputs cov,path32_vitals,obs_hist8,c+cov,c_shuffled+cov,c+path32_vitals,c_shuffled+path32_vitals,c+obs_hist8,c_shuffled+obs_hist8 \
    --horizons 1,4,8 --split-seed 0 --draws 200 --seed 0 --out-dir $AN/turn/${run}_002000 >/dev/null
  n=$((n + 2))
done
echo "submitted $n jobs: memoryless pools $NM, probes $PR, analyses $AN"
