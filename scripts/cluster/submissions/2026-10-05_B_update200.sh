#!/bin/bash
# Acts 2-3 at the memory's peak (TinyFat, CPU; 5 October; results tree L2.5.b): B seed 1 at update 200, next to the
# runs at 400 (2026-10-05_peak_seeds_body.sh) and 5,000. The refit puts the peak at 100-250 updates and 400 a third of
# the way down; feasibility counts at 200 (walking 42k, returns 4.6k, per 1,000 episodes) carry both experiments.
# Collection to the standard, read-outs on c and h, then the path fade (4 shards) and the thirst pre-return patch
# 12 steps before the turn, with the designs used at 400 and 5,000.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
B=mt2_s64_structds_tiles0064_s1; CFG=configs/mt2/sweep64/$B.yaml; RUNS=$W/runs
PK=$W/peak_B200_$V; IV=$W/interventions/peak_B200_$V; mkdir -p $PK/readouts $IV
[[ -f $RUNS/$B/model_000200.pt ]] || { echo "ERROR: $RUNS/$B/model_000200.pt missing" >&2; exit 1; }
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
jid() { local j; j=$("$@"); echo "${j%;*}"; }
col=$(jid "${SB[@]}" --job-name=col_B200 scripts/cluster/mt2_collect_tinyfat.slurm $B 200 $RUNS $CFG $PK 2400 8 \
      8,16,24,31,32,64,128,256 7 config 32)
EP=$PK/activations/episodes/${B}_000200/pool; ids=()
for inp in c h; do
  ids+=($(jid "${SB[@]}" --dependency=afterok:$col --job-name=ro${inp}_B200 scripts/cluster/mt2_probe_tinyfat.slurm \
    linear_readout --episodes-dir $EP --config-path $CFG --run-id $B --ckp 200 --split-seed 0 --record-set sampled \
    --input $inp --seed 0 --extra-targets home_water --out-csv $PK/readouts/${B}_readout_$inp.csv \
    --save-readout $PK/readouts/${B}_readout_$inp.npz))
done
dep=afterok:${ids[0]}:${ids[1]}
common="--run-id $B --ckp 200 --config-path $CFG --runs-dir $RUNS --debug --readout $PK/readouts/${B}_readout_c.npz"
for s in 1 2 3 4; do
  "${SB[@]}" --dependency=$dep --job-name=pf_B200_$s scripts/cluster/mt2_intervene_tinyfat.slurm --experiment fade \
    --fade-hold shadow --edit-target past_offset_8 --eligibility walking --min-distance 4 --edit-state c --hold-steps 16 \
    --follow-steps 16 --needs thirsty,hungry,fed --episodes 2500 --intervene-prob 0.3 --collection-seed $((2110 + s)) \
    $common --readout-h $PK/readouts/${B}_readout_h.npz --out-csv $IV/${B}_000200_path_fade_shard$s.csv >/dev/null
done
"${SB[@]}" --dependency=$dep --job-name=pr_B200_thirst12 scripts/cluster/mt2_intervene_tinyfat.slurm --experiment obs_patch \
  --patch-steps 16 --patch-value 10 --edit-target water_offset --eligibility pre_return --lead-steps 12 --replay \
  --collection-seed 2120 $common --follow-steps 24 --needs thirsty,hungry,fed --episodes 8000 --intervene-prob 0.9 \
  --out-csv $IV/${B}_000200_water_thirst_lead12.csv >/dev/null
echo "submitted: collection $col, read-outs ${ids[*]}, 5 interventions -> $IV"
