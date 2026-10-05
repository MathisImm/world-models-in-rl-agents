#!/bin/bash
# The regrowth ladder, unfrozen (TinyFat, CPU; 5 October). Its "flat" verdict rested on separately fitted, mostly MLP
# probes - the comparison that hid the advantage on the easiest density map. Foliage regrowth also sets how scarce
# food is, so it is the environment variable that should move the body's influence (Act 3).
#
# Eight runs (structured and unstructured x regrowth 0.0125, 0.025, 0.05, 0.2; the base rate 0.1 is the tile ladder's
# mid map), seed 1 at update 5,000, 32-frame pools in hist32/. On each:
#   * the Act 1 battery of the sweep probe round (2026-10-04_overnight_tinyfat_probe_round.sh): position family at
#     ages 8-64 with the coordinate ridge and c+obs against c_shuffled+obs; path offsets and remembered resources at
#     ages 16-64 with ridge against 8/16/32-frame buffers;
#   * a read-out on c, then the retention replay at age 16 (nudge, mean replacement and donor value; food and water).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
OUT=$W/probe_round_$V/regrowth
RET=$W/retention_regrowth_$V
mkdir -p $RET
MLP=(--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3
     --mlp-weight-decays 0,1e-3,1e-2)
POS=(--targets position,spawn_position,spawn_offset --inputs c,obs,none,c+obs,c_shuffled+obs,path32_spawn
     --split-seed 0 --queries-per-class 3 --query-dim 16)
BUF=obs_hist8,c+obs_hist8,c_shuffled+obs_hist8,obs_hist16,c+obs_hist16,c_shuffled+obs_hist16,obs_hist32,c+obs_hist32,c_shuffled+obs_hist32
n=0
jid() { local j; j=$("$@"); echo "${j%;*}"; }
for gen in structds unstr; do
  for r in 0125 0250 0500 2000; do
    run=mt2_s64_${gen}_regrow${r}_s1; cfg=configs/mt2/sweep64/$run.yaml; tag=${gen}_regrow$r
    ep=$W/hist32/activations/episodes/${run}_005000/pool
    [[ -d $ep ]] || { echo "ERROR: $ep missing" >&2; exit 1; }
    python3 - "$ep" <<'EOF' || exit 1
import json, sys
m = json.load(open(sys.argv[1] + "/collection_meta_episodes_v3.json"))
assert m["obs_history"] >= 32 and {8, 16, 32, 64} <= set(m["fixed_ages"]), (m["obs_history"], m["fixed_ages"])
EOF
    for age in 8 16 32 64; do
      "${SB[@]}" --job-name=rgp${age}_$tag scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
        --episodes-dir $ep --config-path $cfg --run-id $run --ckp 5000 --record-set fixed --fixed-age $age "${POS[@]}" \
        --models ridge_coord --refits 1 "${MLP[@]}" --out-dir $OUT/position/age_$age/${run}_005000 >/dev/null
      n=$((n+1))
    done
    for age in 16 32 64; do
      targets=past_offset_8,past_offset_16,nearest_water,nearest_foliage
      (( age >= 32 )) && targets=past_offset_8,past_offset_16,past_offset_32,nearest_water,nearest_foliage
      "${SB[@]}" --job-name=rgm${age}_$tag scripts/cluster/mt2_probe_tinyfat.slurm memory_probes \
        --episodes-dir $ep --config-path $cfg --run-id $run --ckp 5000 --record-set fixed --fixed-age $age \
        --targets $targets --inputs c,obs,none,$BUF --models ridge --patch-radius 3 --split-seed 0 --refits 1 \
        --query-dim 16 "${MLP[@]}" --out-dir $OUT/memory/age_$age/${run}_005000 >/dev/null
      n=$((n+1))
    done
    ro=$(jid "${SB[@]}" --job-name=rgro_$tag scripts/cluster/mt2_probe_tinyfat.slurm linear_readout \
         --episodes-dir $ep --config-path $cfg --run-id $run --ckp 5000 --split-seed 0 --record-set sampled \
         --input c --seed 0 --out-csv $RET/${run}_readout_c.csv --save-readout $RET/${run}_readout_c.npz)
    "${SB[@]}" --dependency=afterok:$ro --job-name=rgrr_$tag scripts/cluster/mt2_analysis_tinyfat.slurm retention_replay.py \
      --episodes-dir $ep --checkpoint $W/runs/$run/model_005000.pt --readout $RET/${run}_readout_c.npz \
      --fixed-age 16 --horizons 1,4,8,16 --out-csv $RET/${run}_age16.csv >/dev/null
    n=$((n+2))
  done
done
echo "submitted $n jobs: probes to $OUT, retention to $RET"
