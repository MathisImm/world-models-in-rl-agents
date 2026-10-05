#!/bin/bash
# The sweep probe round on Woody's free 4-core nodes, with the two neighbours recollected to the standard (5 October).
# Run on the Woody frontend, or elsewhere with MT2_SB and MT2_SQUEUE set (TinyFat:
#   MT2_SB="sbatch.tinyfat --parsable --partition=work,broadwell256,long256" MT2_SQUEUE=squeue.tinyfat). Replaces 2026-10-04_overnight_tinyfat_probe_round.sh, whose 83 jobs (prp*, prm*, prb*)
# waited on Woody's 32-core nodes, most of which are down; cancel those first (scancel by name) - this script refuses
# to start while any of them is queued.
#
#   * the battery is unchanged: position family at ages 8-64 (coordinate ridge, c+obs against c_shuffled+obs,
#     path32_spawn as the positive control), path offsets and remembered resources at ages 16-64 (ridge, against 8-,
#     16- and 32-frame buffers where the pool keeps 32 frames), the MLP bridge on structured 64 and unstructured 64.
#   * the neighbours (structured 45, unstructured 64) are recollected to the collection standard - 2,400 episodes,
#     32 frames, fixed ages 8, 16, 24, 31, 32, 64, 128, 256 - because they are confirmation maps and their sweep pools
#     keep 8 frames. The other five 8-frame density maps run as they are (beyond-frame and beyond-8-frame claims
#     only); they are recollected only if the density results need the longer buffers.
#   * 4 CPUs per job on Woody (the probes of a 1,200-episode pool peaked at 9.5 GB); collections likewise. Woody did
#     not schedule on 5 October (one running job cluster-wide, idle 4-core nodes projected for 7 October), so this
#     ran on TinyFat with its default job size.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
if ${MT2_SQUEUE:-squeue} -u "$USER" -h -o "%j" | grep -qE '^pr[pmb][0-9]+_'; then
  echo "ERROR: jobs of the old probe round are still queued; cancel them first" >&2; exit 1
fi
read -r -a SB <<< "${MT2_SB:-sbatch --parsable --cpus-per-task=4}"
OUT=$W/probe_round_$V; STD=$W/std_$V; RUNS=$W/runs
MLP=(--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3
     --mlp-weight-decays 0,1e-3,1e-2)
POS=(--targets position,spawn_position,spawn_offset --inputs c,obs,none,c+obs,c_shuffled+obs,path32_spawn
     --split-seed 0 --queries-per-class 3 --query-dim 16)
STD_AGES=8,16,24,31,32,64,128,256
n=0
jid() { local j; j=$("$@"); echo "${j%;*}"; }

round() {  # tiles pool frames dependency
  local tiles=$1 ep=$2 frames=$3 dep=() run=mt2_s64_${1}_s1
  [[ -n "$4" ]] && dep=(--dependency=afterok:$4)
  local cfg=configs/mt2/sweep64/$run.yaml buffers="obs_hist8,c+obs_hist8,c_shuffled+obs_hist8"
  (( frames >= 32 )) && buffers="$buffers,obs_hist16,c+obs_hist16,c_shuffled+obs_hist16,obs_hist32,c+obs_hist32,c_shuffled+obs_hist32"
  for age in 8 16 32 64; do
    "${SB[@]}" "${dep[@]}" --job-name=prp${age}_${tiles} scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
      --episodes-dir $ep --config-path $cfg --run-id $run --ckp 5000 --record-set fixed --fixed-age $age "${POS[@]}" \
      --models ridge_coord --refits 1 "${MLP[@]}" --out-dir $OUT/position/age_$age/${run}_005000 >/dev/null
    n=$((n+1))
  done
  for age in 16 32 64; do
    local targets=past_offset_8,past_offset_16,nearest_water,nearest_foliage
    (( age >= 32 )) && targets=past_offset_8,past_offset_16,past_offset_32,nearest_water,nearest_foliage
    "${SB[@]}" "${dep[@]}" --job-name=prm${age}_${tiles} scripts/cluster/mt2_probe_tinyfat.slurm memory_probes \
      --episodes-dir $ep --config-path $cfg --run-id $run --ckp 5000 --record-set fixed --fixed-age $age \
      --targets $targets --inputs c,obs,none,$buffers --models ridge --patch-radius 3 --split-seed 0 --refits 1 \
      --query-dim 16 "${MLP[@]}" --out-dir $OUT/memory/age_$age/${run}_005000 >/dev/null
    n=$((n+1))
  done
  if [[ $tiles == structds_tiles0064 || $tiles == unstr_tiles0064 ]]; then
    for age in 8 16 32; do
      "${SB[@]}" "${dep[@]}" --job-name=prb${age}_${tiles} scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
        --episodes-dir $ep --config-path $cfg --run-id $run --ckp 5000 --record-set fixed --fixed-age $age \
        "${POS[@]}" --models ridge_coord,mlp --refits 3 "${MLP[@]}" --out-dir $OUT/bridge/age_$age/${run}_005000 >/dev/null
      n=$((n+1))
    done
  fi
}

for tiles in structds_tiles0016 structds_tiles0023 structds_tiles0032 structds_tiles0064 \
             unstr_tiles0023 unstr_tiles0032 unstr_tiles0045 unstr_tiles0128 unstr_tiles0256; do
  ep=$W/sweep64/activations/episodes/mt2_s64_${tiles}_s1_005000/pool
  [[ -d $ep ]] || { echo "ERROR: $ep missing" >&2; exit 1; }
  frames=$(python3 -c "import json; print(json.load(open('$ep/collection_meta_episodes_v3.json'))['obs_history'])")
  round $tiles $ep $frames ""
done
for tiles in structds_tiles0045 unstr_tiles0064; do
  run=mt2_s64_${tiles}_s1
  [[ -f $RUNS/$run/model_005000.pt ]] || { echo "ERROR: $RUNS/$run/model_005000.pt missing" >&2; exit 1; }
  [[ -e $STD/activations/episodes/${run}_005000 ]] && { echo "ERROR: $STD already holds $run" >&2; exit 1; }
  col=$(jid "${SB[@]}" --job-name=std_${tiles} scripts/cluster/mt2_collect_tinyfat.slurm \
        $run 5000 $RUNS configs/mt2/sweep64/$run.yaml $STD 2400 8 $STD_AGES 7 config 32)
  round $tiles $STD/activations/episodes/${run}_005000/pool 32 $col
  echo "$run: collection $col"
done
echo "submitted 2 collections and $n probe jobs: probes $OUT, pools $STD"
