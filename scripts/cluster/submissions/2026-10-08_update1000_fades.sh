#!/bin/bash
# Water fade and path fade on B seeds 1-5 at update 1,000 (Woody kl/sl, 4 CPUs; 8 October; results tree L2.5.b). The
# training series of both fades (200, 400, 2,000, 5,000) gets the point where the home routine has appeared (I.5.e):
# water-content use falls between 400 and 2,000, and 1,000 shows whether that drop comes with the switch. The path fade
# completes the same series. Read-outs from 2026-10-07_update1000.sh (finished); designs as at 200 (water fade 8
# shards, path fade 4 shards).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; RO=$W/update1000_dfe613a/readouts; IV=$W/interventions/update1000_fades_$V; mkdir -p $IV
SB=(sbatch --parsable --constraint="kl|sl")
IVS=scripts/cluster/mt2_intervene_tinyfat.slurm
n=0
for s in 1 2 3 4 5; do
  B=mt2_s64_structds_tiles0064_s$s; CFG=configs/mt2/sweep64/$B.yaml; base=$((6000 + 100 * s))
  [[ -f $RO/${B}_001000_readout_c.npz && -f $RO/${B}_001000_readout_h.npz ]] || { echo "ERROR: read-outs missing for $B" >&2; exit 1; }
  common="--run-id $B --ckp 1000 --config-path $CFG --runs-dir $RUNS --debug --readout $RO/${B}_001000_readout_c.npz
          --readout-h $RO/${B}_001000_readout_h.npz"
  for k in 1 2 3 4 5 6 7 8; do
    "${SB[@]}" --job-name=wf_s${s}_1000 $IVS --experiment fade --fade-hold shadow --edit-state c --hold-steps 16 \
      --follow-steps 16 --edit-target water_offset --eligibility nearest_water --min-distance 4 --max-distance 8 \
      --require-approach --needs thirsty --episodes 2500 --intervene-prob 0.9 --collection-seed $((base + k)) $common \
      --out-csv $IV/${B}_001000_fade_thirsty_shard$k.csv >/dev/null
    n=$((n + 1))
  done
  for k in 1 2 3 4; do
    "${SB[@]}" --job-name=pf_s${s}_1000 $IVS --experiment fade --fade-hold shadow --edit-target past_offset_8 \
      --eligibility walking --min-distance 4 --edit-state c --hold-steps 16 --follow-steps 16 --needs thirsty,hungry,fed \
      --episodes 2500 --intervene-prob 0.3 --collection-seed $((base + 10 + k)) $common \
      --out-csv $IV/${B}_001000_path_fade_shard$k.csv >/dev/null
    n=$((n + 1))
  done
done
echo "submitted $n jobs -> $IV"
