#!/bin/bash
# Overnight 4-5 October (TinyFat, CPU): the Act 1 probe round under the agreed standards (ledger: framing.html,
# "Probe standards") on the eleven sweep maps at update 5,000 - the confirmation family, not the pilots.
#
#   * position, spawn cell and spawn offset at fixed ages 8, 16, 32 and 64: the coordinate ridge; the beyond-frame
#     claim as c+obs against c_shuffled+obs; path32_spawn as the positive control. c, obs and none are fitted on their
#     own as well, which is the separate-fit comparison of the published pipeline.
#   * the 8-, 16- and 32-step path offsets and the nearest remembered water and foliage at ages 16, 32 and 64: ridge;
#     the beyond-buffer claim as c+obs_hist8 against c_shuffled+obs_hist8, and with 16 and 32 frames on the pools
#     that keep them.
#   * the bridge: on the reference (structured 64) and its structure neighbour (unstructured 64), the position family
#     at ages 8, 16 and 32 once more with the MLP next to the ridge (3 refits), so the separate-fit, non-linear numbers
#     of the old comparison exist for the appendix on two maps.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SB=(sbatch.tinyfat --parsable --partition=work)
OUT=$W/probe_round_$V
MLP=(--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3
     --mlp-weight-decays 0,1e-3,1e-2)
POS=(--targets position,spawn_position,spawn_offset --inputs c,obs,none,c+obs,c_shuffled+obs,path32_spawn
     --split-seed 0 --queries-per-class 3 --query-dim 16)
n=0
for tiles in structds_tiles0016 structds_tiles0023 structds_tiles0032 structds_tiles0045 structds_tiles0064 \
             unstr_tiles0023 unstr_tiles0032 unstr_tiles0045 unstr_tiles0064 unstr_tiles0128 unstr_tiles0256; do
  run=mt2_s64_${tiles}_s1; cfg=configs/mt2/sweep64/$run.yaml
  ep=$W/sweep64/activations/episodes/${run}_005000/pool
  [[ -d $ep ]] || { echo "ERROR: $ep missing" >&2; exit 1; }
  frames=$(python3 -c "import json; print(json.load(open('$ep/collection_meta_episodes_v3.json'))['obs_history'])")
  buffers="obs_hist8,c+obs_hist8,c_shuffled+obs_hist8"
  (( frames >= 32 )) && buffers="$buffers,obs_hist16,c+obs_hist16,c_shuffled+obs_hist16,obs_hist32,c+obs_hist32,c_shuffled+obs_hist32"
  for age in 8 16 32 64; do
    "${SB[@]}" --job-name=prp${age}_${tiles} scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
      --episodes-dir $ep --config-path $cfg --run-id $run --ckp 5000 --record-set fixed --fixed-age $age "${POS[@]}" \
      --models ridge_coord --refits 1 "${MLP[@]}" --out-dir $OUT/position/age_$age/${run}_005000 >/dev/null
    n=$((n+1))
  done
  for age in 16 32 64; do
    targets=past_offset_8,past_offset_16,nearest_water,nearest_foliage
    (( age >= 32 )) && targets=past_offset_8,past_offset_16,past_offset_32,nearest_water,nearest_foliage
    "${SB[@]}" --job-name=prm${age}_${tiles} scripts/cluster/mt2_probe_tinyfat.slurm memory_probes \
      --episodes-dir $ep --config-path $cfg --run-id $run --ckp 5000 --record-set fixed --fixed-age $age \
      --targets $targets --inputs c,obs,none,$buffers --models ridge --patch-radius 3 --split-seed 0 --refits 1 \
      --query-dim 16 "${MLP[@]}" --out-dir $OUT/memory/age_$age/${run}_005000 >/dev/null
    n=$((n+1))
  done
  if [[ $tiles == structds_tiles0064 || $tiles == unstr_tiles0064 ]]; then
    for age in 8 16 32; do
      "${SB[@]}" --job-name=prb${age}_${tiles} scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
        --episodes-dir $ep --config-path $cfg --run-id $run --ckp 5000 --record-set fixed --fixed-age $age "${POS[@]}" \
        --models ridge_coord,mlp --refits 3 "${MLP[@]}" --out-dir $OUT/bridge/age_$age/${run}_005000 >/dev/null
      n=$((n+1))
    done
  fi
done
echo "submitted $n probe jobs to $OUT"
