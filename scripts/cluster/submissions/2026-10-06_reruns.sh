#!/bin/bash
# Reruns of the night's failures (TinyFat, CPU; 6 October), designs unchanged:
#   * water fade, B seed 2 at 2,000, shards 3, 6, 7 (2026-10-05_trained_2000.sh): stopped by the shadow guard at
#     1.5-2.2e-3 absolute drift on cell units up to 889 in size - float32 rounding; the guard is now relative to the
#     unit's size. Same collection seeds (3200 + shard), new output directory; the failed partial files stay.
#   * BPTT-8 position battery at 2,700 (2026-10-05_ready_leaves.sh): ImportError while the checkout was being pulled.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
run=mt2_s64_structds_tiles0064_s2; ro=$W/seeds2000_509ef6e/readouts; IV=$W/interventions/reruns_$V; mkdir -p $IV
for k in 3 6 7; do
  "${SB[@]}" --job-name=wf_B2_$k scripts/cluster/mt2_intervene_tinyfat.slurm --experiment fade --fade-hold shadow \
    --edit-state c --hold-steps 16 --follow-steps 16 --edit-target water_offset --eligibility nearest_water \
    --min-distance 4 --max-distance 8 --require-approach --needs thirsty --episodes 2500 --intervene-prob 0.9 \
    --collection-seed $((3200 + k)) --run-id $run --ckp 2000 --config-path configs/mt2/sweep64/$run.yaml \
    --runs-dir $W/runs --debug --readout $ro/${run}_readout_c.npz --readout-h $ro/${run}_readout_h.npz \
    --out-csv $IV/${run}_002000_fade_thirsty_shard$k.csv
done
run=pilot_m96_struct_tiles0150_s1; ep=$W/bptt_fcf0120/activations/episodes/${run}_002700/pool
for age in 8 16 32 64; do
  "${SB[@]}" --job-name=wp${age}_bptt8 scripts/cluster/mt2_probe_tinyfat.slurm episode_probes --episodes-dir $ep \
    --config-path configs/mt2/pilot/$run.yaml --run-id $run --ckp 2700 --record-set fixed --fixed-age $age \
    --targets position,spawn_position,spawn_offset --inputs c,obs,none,c+obs,c_shuffled+obs,path32_spawn --split-seed 0 \
    --queries-per-class 3 --query-dim 16 --models ridge_coord --refits 1 --mlp-batch-size 1024 --mlp-max-steps 20000 \
    --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2 \
    --out-dir $W/probe_round_fcf0120/bptt8/position/age_$age/$run
done
