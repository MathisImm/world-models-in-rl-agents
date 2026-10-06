#!/bin/bash
# The BPTT-8 position probes again (TinyFat, CPU; 6 October; results tree L2.4). The rerun of 2026-10-06_reruns.sh
# refused to start: the first attempt (mixed code versions) had left one fit in probe_round_fcf0120/bptt8/position,
# and episode_probes will not write into a directory with predictions. Same arguments, a new directory; the partial
# one is in the deletion queue.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
run=pilot_m96_struct_tiles0150_s1; ep=$W/bptt_fcf0120/activations/episodes/${run}_002700/pool
OUT=$W/probe_round_fcf0120/bptt8_position_$V
[[ -d $ep ]] || { echo "ERROR: $ep missing" >&2; exit 1; }
[[ -e $OUT ]] && { echo "ERROR: $OUT exists" >&2; exit 1; }
for age in 8 16 32 64; do
  "${SB[@]}" --job-name=wp${age}_bptt8 scripts/cluster/mt2_probe_tinyfat.slurm episode_probes --episodes-dir $ep \
    --config-path configs/mt2/pilot/$run.yaml --run-id $run --ckp 2700 --record-set fixed --fixed-age $age \
    --targets position,spawn_position,spawn_offset --inputs c,obs,none,c+obs,c_shuffled+obs,path32_spawn --split-seed 0 \
    --queries-per-class 3 --query-dim 16 --models ridge_coord --refits 1 --mlp-batch-size 1024 --mlp-max-steps 20000 \
    --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2 \
    --out-dir $OUT/position/age_$age/$run
done
echo "outputs -> $OUT"
