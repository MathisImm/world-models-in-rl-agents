#!/bin/bash
# A larger collection of the memoryless control for age 256 (TinyFat, CPU; 10 October; results tree I.2.d). In the
# 2,000 pools (nomem2000_73fe140, 2,400 episodes, collection seed 7) few memoryless lives reach 256, so cells with
# fewer than 100 test records are withheld: seed 4 on every target (37-70 records), seeds 1, 2 and 5 on the nearest
# foliage (67-83). Here each seed gets a new pool of 9,600 episodes (four times the records) on the same probe maps,
# with its own collection seed (11), recording only age 256 (one sampled state per life, to keep the pool small), and
# the age-256 fits of Fig. 2a-c on it: the position family beyond the view and beyond the last 32 views, and the
# memory targets (path offsets, nearest resources, main water) beyond the view and the 8/16/32-view buffers. Same
# probes and settings as probe_ages_66607ef, probe_home_0ad4f63 and probe_position_buffer_3cc6ee5; the old pools and
# their fits are not touched. The 256 points of the control then come from this pool, ages 8-128 from the old one.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; NM=$W/nomem256_$V; PR=$W/probe_nomem256_$V; mkdir -p "$PR"
MLP="--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"
POS_IN=c,obs,none,c+obs,c_shuffled+obs,obs_hist32,c+obs_hist32,c_shuffled+obs_hist32
VIEW=c,obs,none,c+obs,c_shuffled+obs
BUF=obs_hist8,c+obs_hist8,c_shuffled+obs_hist8,obs_hist16,c+obs_hist16,c_shuffled+obs_hist16,obs_hist32,c+obs_hist32,c_shuffled+obs_hist32
MEM_T=past_offset_8,past_offset_16,past_offset_32,nearest_water,nearest_foliage,home_water
PRB=scripts/cluster/mt2_probe_tinyfat.slurm
sub() {   # name dependency script args...; prints the job id
  local name=$1 dep=$2; shift 2
  local d=(); [[ -n "$dep" ]] && d=(--dependency=afterok:$dep)
  local j; j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 "${d[@]}" --job-name=$name "$@")
  echo "${j%;*}"
}
n=0
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_nomem_s$s; cfg=configs/mt2/sweep64/$run.yaml; ep=$NM/activations/episodes/${run}_002000/pool
  [[ -f $RUNS/$run/model_002000.pt && -f $cfg ]] || { echo "ERROR: checkpoint or config missing for $run" >&2; exit 1; }
  col=$(sub c256_nm$s "" scripts/cluster/mt2_collect_tinyfat.slurm $run 2000 $RUNS $cfg $NM 9600 1 256 11 config 32)
  sub tp256_nm$s "$col" $PRB episode_probes --episodes-dir $ep --config-path $cfg --run-id $run --ckp 2000 \
    --record-set fixed --fixed-age 256 --targets position,spawn_position,spawn_offset --inputs $POS_IN \
    --split-seed 0 --queries-per-class 3 --query-dim 16 --models ridge_coord --refits 1 $MLP \
    --out-dir $PR/position/age_256/${run}_002000 >/dev/null
  sub tm256_nm$s "$col" $PRB memory_probes --episodes-dir $ep --config-path $cfg --run-id $run --ckp 2000 \
    --record-set fixed --fixed-age 256 --targets $MEM_T --inputs $VIEW,$BUF --models ridge --patch-radius 3 \
    --split-seed 0 --refits 1 --query-dim 16 $MLP --out-dir $PR/memory/age_256/${run}_002000 >/dev/null
  n=$((n + 3))
done
echo "submitted $n jobs: pools -> $NM, fits -> $PR"
