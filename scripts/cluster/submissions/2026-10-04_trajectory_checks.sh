#!/bin/bash
# Is the rise-and-fall of the long-lag memory along training real? (Woody, CPU; 4-5 October)
#
# On the reference B (sweep structured 64, seed 1) the path offsets and the spawn code peak at updates 100-300 and
# fall back by 1,000. Checks, each against one confound:
#   1. replication     - seeds 2 and 3 of B at the same checkpoints (0-2,000): one run's idiosyncrasy?
#   2. old run         - the Structured Big pilot (256 units, BPTT 16, sparse) at 0-3,396 under the same protocol:
#                        reconciles the old trajectory (sampled records, class probes; onset at 150-200) with this one
#   3. heading         - c+path2 against c_shuffled+path2 for the path offsets: early agents walk straight, so the
#                        offset k steps back is about k times the heading - a heading code would pass for path memory
#   4. task shift      - the main-water offset (home_water) at the same checkpoints: does a main-water code rise as
#                        the spawn code falls, once agents settle into trips from a main water?
#   5. linear access   - the MLP next to the ridge on B at updates 100, 300, 1,000 and 3,000: information lost, or
#                        only harder to read linearly?
# Replicates and the old run get the full training-length battery (as in 2026-10-04_overnight_woody.sh) with the
# heading and main-water probes included; B gets 3 and 4 on its existing pools, and 5.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SB=(sbatch --parsable --constraint=icx)
RUNS=$W/runs
MLP=(--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3
     --mlp-weight-decays 0,1e-3,1e-2)
POS_INPUTS=c,obs,none,c+obs,c_shuffled+obs,path32_spawn
PATH_INPUTS=c,obs,obs_hist8,obs_hist16,none,c+obs_hist8,c_shuffled+obs_hist8,c+obs_hist16,c_shuffled+obs_hist16,path2,c+path2,c_shuffled+path2
n=0

position_probe() {  # run cfg ckp pool out age model refits [dep]
  local dep=(); [[ -n "${9:-}" ]] && dep=(--dependency=afterok:$9)
  "${SB[@]}" "${dep[@]}" --job-name=tp${6}_$3 scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
    --episodes-dir $4 --config-path $2 --run-id $1 --ckp $3 --record-set fixed --fixed-age $6 \
    --targets position,spawn_position,spawn_offset --inputs ${10:-$POS_INPUTS} --models $7 --split-seed 0 \
    --refits $8 --queries-per-class 3 --query-dim 16 "${MLP[@]}" --out-dir $5 >/dev/null
  n=$((n+1))
}
path_probe() {      # run cfg ckp pool out age model refits inputs targets [dep]
  local dep=(); [[ -n "${11:-}" ]] && dep=(--dependency=afterok:${11})
  "${SB[@]}" "${dep[@]}" --job-name=tm${6}_$3 scripts/cluster/mt2_probe_tinyfat.slurm memory_probes \
    --episodes-dir $4 --config-path $2 --run-id $1 --ckp $3 --record-set fixed --fixed-age $6 \
    --targets ${10} --inputs $9 --models $7 --patch-radius 3 --split-seed 0 --refits $8 --query-dim 16 "${MLP[@]}" \
    --out-dir $5 >/dev/null
  n=$((n+1))
}

battery() {         # run cfg root ckp...
  local run=$1 cfg=$2 root=$3; shift 3
  for ckp in "$@"; do
    c6=$(printf %06d $ckp); ep=$root/activations/episodes/${run}_$c6/pool
    [[ -f $RUNS/$run/model_$c6.pt ]] || { echo "ERROR: $RUNS/$run/model_$c6.pt missing" >&2; exit 1; }
    [[ -e $root/activations/episodes/${run}_$c6 ]] && { echo "ERROR: $root already holds ${run}_$c6" >&2; exit 1; }
    col=$("${SB[@]}" --job-name=tc_$ckp scripts/cluster/mt2_collect_tinyfat.slurm \
          $run $ckp $RUNS $cfg $root 800 8 8,16,32,64 7 config 32)
    for age in 8 16 32; do
      position_probe $run $cfg $ckp $ep $root/probes/position/age_$age/${run}_$c6 $age ridge_coord 1 $col
    done
    for age in 16 32; do
      path_probe $run $cfg $ckp $ep $root/probes/path/age_$age/${run}_$c6 $age ridge 1 $PATH_INPUTS \
        past_offset_8,past_offset_16,home_water $col
    done
  done
}

# 1. replication, seeds 2 and 3
for s in 2 3; do
  battery mt2_s64_structds_tiles0064_s$s configs/mt2/sweep64/mt2_s64_structds_tiles0064_s$s.yaml $W/trainlen_B_s${s}_$V \
    0 25 50 75 100 150 200 250 300 400 500 750 1000 1500 2000
done
# 2. the old Structured Big run under the new protocol
battery pilot_m96_sbig_long_s1 configs/mt2/pilot/pilot_m96_sbig_long_s1.yaml $W/trainlen_sbig_$V \
  0 50 100 150 200 250 300 400 500 750 1000 1500 2000 3000 3396

# 3 and 4 on B's existing pools; 5 at four checkpoints
B=mt2_s64_structds_tiles0064_s1; CFG=configs/mt2/sweep64/$B.yaml; TL=$W/trainlen_B_dba2c7b
for ckp in 0 25 50 75 100 150 200 250 300 400 500 750 1000 1500 2000 3000 5000; do
  c6=$(printf %06d $ckp); ep=$TL/activations/episodes/${B}_$c6/pool
  dep=""
  [[ -f $ep/collection_meta_episodes_v3.json ]] || dep=$(squeue -u "$USER" -h -o "%i %j" | awk -v j="tlc_$ckp" '$2 == j {print $1}')
  for age in 16 32; do
    path_probe $B $CFG $ckp $ep $TL/probes/path_heading_main/age_$age/${B}_$c6 $age ridge 1 \
      c,none,obs_hist8,c+obs_hist8,c_shuffled+obs_hist8,path2,c+path2,c_shuffled+path2 \
      past_offset_8,past_offset_16,home_water $dep
  done
done
for ckp in 100 300 1000 3000; do
  c6=$(printf %06d $ckp); ep=$TL/activations/episodes/${B}_$c6/pool
  position_probe $B $CFG $ckp $ep $TL/probes/mlp_check/position/${B}_$c6 32 ridge_coord,mlp 3 "" c,none,c+obs,c_shuffled+obs
  path_probe $B $CFG $ckp $ep $TL/probes/mlp_check/path/${B}_$c6 32 ridge,mlp 3 c,none,c+obs_hist8,c_shuffled+obs_hist8 \
    past_offset_16
done
echo "submitted $n probe jobs and 45 collections"
