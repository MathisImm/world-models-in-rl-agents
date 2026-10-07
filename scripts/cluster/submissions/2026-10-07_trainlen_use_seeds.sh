#!/bin/bash
# Acts 2-3 over training on B seeds 2-5 at updates 200 and 400 (TinyFat, CPU; 7 October; results tree L2.5.b). On seed
# 1 the use of the water content falls with training (drinking -8 points per unit alpha at 200 / 400, -1.8 at 2,000)
# while the path trace keeps carrying forward progress (share ~1 throughout), and thirst steers the return only later.
# For the main text these need seeds. Per seed and checkpoint, the design of seed 1 (2026-10-05_B_update200.sh,
# 2026-10-06_water_fade_B200.sh): a standard collection (2,400 episodes, 32 frames, fixed ages), read-outs on c and h,
# then the water fade (8 shards), the path fade (4 shards) and the thirst pre-return (12 steps before).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; PK=$W/trainlen_use_$V; IV=$W/interventions/trainlen_use_$V; mkdir -p $PK/readouts $IV
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
IVS=scripts/cluster/mt2_intervene_tinyfat.slurm
jid() { local j; j=$("$@"); echo "${j%;*}"; }
n=0
for s in 2 3 4 5; do
  B=mt2_s64_structds_tiles0064_s$s; CFG=configs/mt2/sweep64/$B.yaml
  for ckp in 200 400; do
    c6=$(printf %06d $ckp); tag=s${s}_$ckp; base=$((5000 + 100 * s + (ckp == 400 ? 50 : 0)))
    [[ -f $RUNS/$B/model_$c6.pt ]] || { echo "ERROR: $RUNS/$B/model_$c6.pt missing" >&2; exit 1; }
    col=$(jid "${SB[@]}" --job-name=col_$tag scripts/cluster/mt2_collect_tinyfat.slurm $B $ckp $RUNS $CFG $PK 2400 8 \
          8,16,24,31,32,64,128,256 7 config 32)
    EP=$PK/activations/episodes/${B}_$c6/pool; ids=()
    for inp in c h; do
      ids+=($(jid "${SB[@]}" --dependency=afterok:$col --job-name=ro${inp}_$tag scripts/cluster/mt2_probe_tinyfat.slurm \
        linear_readout --episodes-dir $EP --config-path $CFG --run-id $B --ckp $ckp --split-seed 0 --record-set sampled \
        --input $inp --seed 0 --extra-targets home_water --out-csv $PK/readouts/${B}_${c6}_readout_$inp.csv \
        --save-readout $PK/readouts/${B}_${c6}_readout_$inp.npz))
    done
    dep=afterok:${ids[0]}:${ids[1]}
    common="--run-id $B --ckp $ckp --config-path $CFG --runs-dir $RUNS --debug --readout $PK/readouts/${B}_${c6}_readout_c.npz
            --readout-h $PK/readouts/${B}_${c6}_readout_h.npz"
    for k in 1 2 3 4 5 6 7 8; do
      "${SB[@]}" --dependency=$dep --job-name=wf_$tag $IVS --experiment fade --fade-hold shadow --edit-state c \
        --hold-steps 16 --follow-steps 16 --edit-target water_offset --eligibility nearest_water --min-distance 4 \
        --max-distance 8 --require-approach --needs thirsty --episodes 2500 --intervene-prob 0.9 \
        --collection-seed $((base + k)) $common --out-csv $IV/${B}_${c6}_fade_thirsty_shard$k.csv >/dev/null
    done
    for k in 1 2 3 4; do
      "${SB[@]}" --dependency=$dep --job-name=pf_$tag $IVS --experiment fade --fade-hold shadow --edit-target past_offset_8 \
        --eligibility walking --min-distance 4 --edit-state c --hold-steps 16 --follow-steps 16 --needs thirsty,hungry,fed \
        --episodes 2500 --intervene-prob 0.3 --collection-seed $((base + 10 + k)) $common \
        --out-csv $IV/${B}_${c6}_path_fade_shard$k.csv >/dev/null
    done
    "${SB[@]}" --dependency=$dep --job-name=pr_$tag $IVS --experiment obs_patch --patch-steps 16 --patch-value 10 \
      --edit-target water_offset --eligibility pre_return --lead-steps 12 --replay --collection-seed $((base + 20)) \
      $common --follow-steps 24 --needs thirsty,hungry,fed --episodes 8000 --intervene-prob 0.9 \
      --out-csv $IV/${B}_${c6}_water_thirst_lead12.csv >/dev/null
    n=$((n + 16))
  done
done
echo "submitted $n jobs: pools and read-outs $PK, interventions $IV"
