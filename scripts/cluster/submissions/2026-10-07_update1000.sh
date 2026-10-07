#!/bin/bash
# B seeds 1-5 at update 1,000 (TinyFat, CPU; 7 October; results tree L2.5.b, I.5.e). The behaviour curve shows agents
# hardly return at 200-400 (2-7 % of trips) and have a home routine from ~750-1,000 (30-44 %), so the thirst pre-return
# at 200 / 400 had no return to steer. Update 1,000 has the returns and an already fallen memory. Per seed: a standard
# collection, read-outs on c and h, and the thirst pre-return (12 steps before), the design of seed 1 at 200. The
# read-out job ids go to $PK/readout_jobs.txt so further experiments can follow them.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; PK=$W/update1000_$V; IV=$W/interventions/update1000_$V; mkdir -p $PK/readouts $IV
SB=(sbatch.tinyfat --parsable --partition=work,broadwell256,long256)
jid() { local j; j=$("$@"); echo "${j%;*}"; }
: > $PK/readout_jobs.txt
for s in 1 2 3 4 5; do
  B=mt2_s64_structds_tiles0064_s$s; CFG=configs/mt2/sweep64/$B.yaml; base=$((6000 + 100 * s))
  [[ -f $RUNS/$B/model_001000.pt ]] || { echo "ERROR: $RUNS/$B/model_001000.pt missing" >&2; exit 1; }
  col=$(jid "${SB[@]}" --job-name=col_s${s}_1000 scripts/cluster/mt2_collect_tinyfat.slurm $B 1000 $RUNS $CFG $PK 2400 8 \
        8,16,24,31,32,64,128,256 7 config 32)
  EP=$PK/activations/episodes/${B}_001000/pool; ids=()
  for inp in c h; do
    ids+=($(jid "${SB[@]}" --dependency=afterok:$col --job-name=ro${inp}_s${s}_1000 scripts/cluster/mt2_probe_tinyfat.slurm \
      linear_readout --episodes-dir $EP --config-path $CFG --run-id $B --ckp 1000 --split-seed 0 --record-set sampled \
      --input $inp --seed 0 --extra-targets home_water --out-csv $PK/readouts/${B}_001000_readout_$inp.csv \
      --save-readout $PK/readouts/${B}_001000_readout_$inp.npz))
  done
  echo "$s ${ids[0]} ${ids[1]}" >> $PK/readout_jobs.txt
  "${SB[@]}" --dependency=afterok:${ids[0]}:${ids[1]} --job-name=pr_s${s}_1000 scripts/cluster/mt2_intervene_tinyfat.slurm \
    --experiment obs_patch --patch-steps 16 --patch-value 10 --edit-target water_offset --eligibility pre_return \
    --lead-steps 12 --replay --collection-seed $((base + 20)) --run-id $B --ckp 1000 --config-path $CFG --runs-dir $RUNS \
    --debug --readout $PK/readouts/${B}_001000_readout_c.npz --follow-steps 24 --needs thirsty,hungry,fed \
    --episodes 8000 --intervene-prob 0.9 --out-csv $IV/${B}_001000_water_thirst_lead12.csv >/dev/null
done
echo "submitted 20 jobs: pools and read-outs $PK (job ids in readout_jobs.txt), interventions $IV"
