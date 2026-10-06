#!/bin/bash
# Original Easy at update 2,000, seeds 1-2 (TinyFat, CPU; 6 October; results tree I.1.e, L2.6). Original Hard keeps
# little memory and its agents almost never return (2 % of trips; 1.1 trips per life). Easy has the same generator and
# map (48x48, original structure) with regrowth 0.05 and 10 agents instead of 0.025 and 20, so Easy against Hard is a
# harshness contrast within one map family. The design of Original Hard in 2026-10-05_trained_2000.sh: a standard
# collection (2,400 episodes, 32 frames, fixed ages), the Act 1 battery, and the excursion analysis. Act 1 only;
# interventions follow if the memory is clear.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; T2=$W/easy2000_$V; PR=$W/probe_round_easy2000_$V; BE=$W/behaviour_easy2000_$V
mkdir -p $PR $BE
MLP="--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"
POS_IN=c,obs,none,c+obs,c_shuffled+obs,path32_spawn
BUF=obs_hist8,c+obs_hist8,c_shuffled+obs_hist8,obs_hist16,c+obs_hist16,c_shuffled+obs_hist16,obs_hist32,c+obs_hist32,c_shuffled+obs_hist32
PRB=scripts/cluster/mt2_probe_tinyfat.slurm
sub() {   # name dependency script args...; prints the job id
  local name=$1 dep=$2; shift 2
  local d=(); [[ -n "$dep" ]] && d=(--dependency=afterok:$dep)
  local j; j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 "${d[@]}" --job-name=$name "$@")
  echo "${j%;*}"
}
n=0
for s in 1 2; do
  run=mt2_t1_orig_easy_h64_s$s; cfg=configs/mt2/table1/$run.yaml; ep=$T2/activations/episodes/${run}_002000/pool
  [[ -f $RUNS/$run/model_002000.pt && -f $cfg ]] || { echo "ERROR: checkpoint or config missing for $run" >&2; exit 1; }
  [[ -e $T2/activations/episodes/${run}_002000 ]] && { echo "ERROR: $T2 already holds ${run}_002000" >&2; exit 1; }
  col=$(sub col_easy$s "" scripts/cluster/mt2_collect_tinyfat.slurm $run 2000 $RUNS $cfg $T2 2400 8 8,16,24,31,32,64,128,256 7 config 32)
  for age in 8 16 32 64; do
    sub tp${age}_easy$s "$col" $PRB episode_probes --episodes-dir $ep --config-path $cfg --run-id $run --ckp 2000 \
      --record-set fixed --fixed-age $age --targets position,spawn_position,spawn_offset --inputs $POS_IN \
      --split-seed 0 --queries-per-class 3 --query-dim 16 --models ridge_coord --refits 1 $MLP \
      --out-dir $PR/position/age_$age/${run}_002000 >/dev/null
  done
  for age in 16 32 64; do
    t=past_offset_8,past_offset_16,nearest_water,nearest_foliage
    (( age >= 32 )) && t=$t,past_offset_32
    sub tm${age}_easy$s "$col" $PRB memory_probes --episodes-dir $ep --config-path $cfg --run-id $run --ckp 2000 \
      --record-set fixed --fixed-age $age --targets $t --inputs c,obs,none,$BUF --models ridge --patch-radius 3 \
      --split-seed 0 --refits 1 --query-dim 16 $MLP --out-dir $PR/memory/age_$age/${run}_002000 >/dev/null
  done
  sub exc_easy$s "$col" $PRB behaviour --episodes-dir $ep --run-id $run --ckp 2000 --design excursions \
    --min-distance 4 --margin 2 --choice-every 2 --horizon 8 --low-level 40 --high-level 70 --seed 0 \
    --out-csv $BE/${run}_002000_excursions.csv >/dev/null
  n=$((n + 9))
done
echo "submitted $n jobs: pools $T2, probes $PR, behaviour $BE"
