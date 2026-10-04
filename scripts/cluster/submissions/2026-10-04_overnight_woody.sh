#!/bin/bash
# Overnight 4-5 October (Woody, CPU): the confirmation inputs of the run plan (ledger: framing.html, "The run plan").
#
#   1. Read-outs on the reference B (sweep structured 64 tiles, update 5,000, 32-frame pool already collected), c
#      and h, Manhattan targets, with the main-water target: what the confirmation interventions on B need.
#   2. 32-frame collections of the two neighbours and the corner (structured 45, unstructured 64, unstructured 23;
#      their pools so far keep 8 frames), 2,400 episodes, fixed ages up to 256 with 24 and 31 for exact replay;
#      read-outs on each.
#   3. Training length of B: collections at 17 checkpoints from 0 to 5,000 (densest at 0-300, where the onset is
#      expected), identical settings at every checkpoint, and the probes of the agreed standards on each:
#        - position, spawn cell and spawn offset at ages 8, 16 and 32 with the coordinate ridge; the beyond-frame
#          claim as c+obs against c_shuffled+obs; path32_spawn as the positive control;
#        - the 8- and 16-step path offsets at ages 16 and 32 with ridge; the beyond-buffer claim as c+obs_hist8/16
#          against c_shuffled+obs_hist8/16.
#      Early checkpoints may have too few lives reaching age 32; those probe jobs stop with an empty split.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
SB=(sbatch --parsable --constraint=icx)
RUNS=$W/runs
CFG_DIR=configs/mt2/sweep64
MLP=(--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3
     --mlp-weight-decays 0,1e-3,1e-2)

readouts() {   # pool, run, ckp, out dir, [dependency]
  local dep=(); [[ -n "${5:-}" ]] && dep=(--dependency=afterok:$5)
  for inp in c h; do
    "${SB[@]}" "${dep[@]}" --job-name=ro${inp}_${2:8:16} scripts/cluster/mt2_probe_tinyfat.slurm linear_readout \
      --episodes-dir "$1" --config-path $CFG_DIR/$2.yaml --run-id $2 --ckp $3 --split-seed 0 --record-set sampled \
      --input $inp --seed 0 --extra-targets home_water --out-csv $4/${2}_readout_$inp.csv \
      --save-readout $4/${2}_readout_$inp.npz
  done
}

# 1. read-outs on B
RO=$W/readouts_$V; mkdir -p $RO
B=mt2_s64_structds_tiles0064_s1
readouts $W/sweep64/activations/episodes/${B}_005000/pool $B 5000 $RO | paste -sd' ' | sed 's/^/B read-outs: /'

# 2. 32-frame neighbours and corner, with read-outs
H32=$W/hist32_sweep
for r in mt2_s64_structds_tiles0045_s1 mt2_s64_unstr_tiles0064_s1 mt2_s64_unstr_tiles0023_s1; do
  [[ -e $H32/activations/episodes/${r}_005000 ]] && { echo "ERROR: $H32 already holds $r" >&2; exit 1; }
  col=$("${SB[@]}" --job-name=h32_${r:8:16} scripts/cluster/mt2_collect_tinyfat.slurm \
        $r 5000 $RUNS $CFG_DIR/$r.yaml $H32 2400 8 8,16,24,31,64,128,256 7 config 32)
  echo "$r: collect $col, read-outs $(readouts $H32/activations/episodes/${r}_005000/pool $r 5000 $RO $col | paste -sd' ')"
done

# 3. training length of B
TL=$W/trainlen_B_$V
n=0
for ckp in 0 25 50 75 100 150 200 250 300 400 500 750 1000 1500 2000 3000 5000; do
  c6=$(printf %06d $ckp); EP=$TL/activations/episodes/${B}_$c6/pool
  [[ -f $RUNS/$B/model_$c6.pt ]] || { echo "ERROR: $RUNS/$B/model_$c6.pt missing" >&2; exit 1; }
  col=$("${SB[@]}" --job-name=tlc_$ckp scripts/cluster/mt2_collect_tinyfat.slurm \
        $B $ckp $RUNS $CFG_DIR/$B.yaml $TL 800 8 8,16,32,64 7 config 32)
  for age in 8 16 32; do
    "${SB[@]}" --dependency=afterok:$col --job-name=tlp${age}_$ckp scripts/cluster/mt2_probe_tinyfat.slurm \
      episode_probes --episodes-dir $EP --config-path $CFG_DIR/$B.yaml --run-id $B --ckp $ckp --record-set fixed \
      --fixed-age $age --targets position,spawn_position,spawn_offset \
      --inputs c,obs,none,c+obs,c_shuffled+obs,path32_spawn --models ridge_coord --split-seed 0 --refits 1 \
      --queries-per-class 3 --query-dim 16 "${MLP[@]}" --out-dir $TL/probes/position/age_$age/${B}_$c6 >/dev/null
    n=$((n+1))
  done
  for age in 16 32; do
    "${SB[@]}" --dependency=afterok:$col --job-name=tlm${age}_$ckp scripts/cluster/mt2_probe_tinyfat.slurm \
      memory_probes --episodes-dir $EP --config-path $CFG_DIR/$B.yaml --run-id $B --ckp $ckp --record-set fixed \
      --fixed-age $age --targets past_offset_8,past_offset_16 \
      --inputs c,obs,obs_hist8,obs_hist16,none,c+obs_hist8,c_shuffled+obs_hist8,c+obs_hist16,c_shuffled+obs_hist16 \
      --models ridge --patch-radius 3 --split-seed 0 --refits 1 --query-dim 16 "${MLP[@]}" \
      --out-dir $TL/probes/path/age_$age/${B}_$c6 >/dev/null
    n=$((n+1))
  done
  echo "B @ $ckp: collect $col"
done
echo "submitted $n training-length probe jobs to $TL"
