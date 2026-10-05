#!/bin/bash
# Three decisions of 5 October (ledger: progress.html), TinyFat (CPU; Woody's icx nodes are mostly down).
#   III.5.b  how the body acts, confirmed on B at 5,000: the body ladder on h (thirst into fed agents, satiety into
#            thirsty ones; the pilot design of 2026-09-19_body_capped.sh) and the gate attribution (gate_pathway.py).
#            The recency split of the observation patch is an analysis of III.2.b's output, no job here.
#   L2.5.b   Acts 2-3 near the memory's peak: B seed 1 at update 400 (the last checkpoint before the long-lag codes
#            fall back, and the most competent agents on the plateau), collected like B's 5,000 pool, read out on c
#            and h, then the path fade and the thirst pre-return patch with the 5,000 designs.
#   R.8      the five seeds at 2,000: pools like B's 5,000 pool and read-outs on c and h for seeds 1-5, so the core
#            experiments can run on all five once the B confirmations show which are worth it (not submitted here).
#   I.1.c    the Act 1 battery of seeds 2-3 (2026-10-04_trajectory_checks.sh) at 2,000 on seeds 4 and 5.
# DRY=1 prints the commands instead of submitting.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
[[ -n "${DRY:-}" ]] || git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V" >&2
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; RO=$W/readouts_dba2c7b; IV=$W/interventions/peak_body_$V; PK=$W/peak_B_$V; S5=$W/seeds2000_$V
mkdir -p $IV $PK/readouts $S5/readouts
JOBS=$IV/submitted_jobs.txt; : > $JOBS
MLP="--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"
sub() {   # name dependency script args...; prints the job id
  local name=$1 dep=$2; shift 2
  if [[ -n "${DRY:-}" ]]; then echo "[$name${dep:+ after $dep}] $*" >&2; echo "$name" >> $JOBS; echo "$name"; return; fi
  local d=(); [[ -n "$dep" ]] && d=(--dependency=afterok:$dep)
  local j; j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 "${d[@]}" --job-name=$name "$@")
  echo "$name ${j%;*}" >> $JOBS; echo "${j%;*}"
}
B=mt2_s64_structds_tiles0064_s1
IVS=scripts/cluster/mt2_intervene_tinyfat.slurm
PRB=scripts/cluster/mt2_probe_tinyfat.slurm
cfg() { echo configs/mt2/sweep64/$1.yaml; }
collect() {  # name run ckp root episodes fixed_ages; checks first, prints the job id
  local c6; c6=$(printf %06d $3)
  [[ -n "${DRY:-}" || -f $RUNS/$2/model_$c6.pt ]] || { echo "ERROR: $RUNS/$2/model_$c6.pt missing" >&2; exit 1; }
  [[ -e $4/activations/episodes/${2}_$c6 ]] && { echo "ERROR: $4 already holds ${2}_$c6" >&2; exit 1; }
  sub $1 "" scripts/cluster/mt2_collect_tinyfat.slurm $2 $3 $RUNS $(cfg $2) $4 $5 8 $6 7 config 32
}
readouts() {  # tag run ckp pool out dep; prints "c-job:h-job"
  local ids=()
  for inp in c h; do
    ids+=($(sub ro${inp}_$1 "$6" $PRB linear_readout --episodes-dir $4 --config-path $(cfg $2) --run-id $2 --ckp $3 \
      --split-seed 0 --record-set sampled --input $inp --seed 0 --extra-targets home_water \
      --out-csv $5/${2}_readout_$inp.csv --save-readout $5/${2}_readout_$inp.npz))
  done
  echo "${ids[0]}:${ids[1]}"
}
B_AGES=8,16,32,64,128,256   # B's 5,000 pool

# --- III.5.b: the body on B at 5,000 --------------------------------------------------------------------------
body="--run-id $B --ckp 5000 --config-path $(cfg $B) --runs-dir $RUNS --debug --experiment body --edit-target water_level \
  --edit-state h --readout $RO/${B}_readout_c.npz --readout-h $RO/${B}_readout_h.npz --eligibility nearest_water \
  --body-sigmas 0,0.6,1.2,1.8,2.4 --hold-steps 16 --follow-steps 16 --episodes 4000 --intervene-prob 0.5"
sub body_thirst_B "" $IVS $body --body-direction -1 --needs fed --collection-seed 2001 \
  --out-csv $IV/${B}_body_thirst.csv >/dev/null
sub body_sated_B "" $IVS $body --body-direction 1 --needs thirsty --collection-seed 2002 \
  --out-csv $IV/${B}_body_sated.csv >/dev/null
sub gates_B "" scripts/cluster/mt2_analysis_tinyfat.slurm gate_pathway.py \
  --episodes-dir $W/sweep64/activations/episodes/${B}_005000/pool --checkpoint $RUNS/$B/model_005000.pt >/dev/null

# --- L2.5.b: B at update 400 ----------------------------------------------------------------------------------
col=$(collect col_B400 $B 400 $PK 2400 $B_AGES)
ro=$(readouts B400 $B 400 $PK/activations/episodes/${B}_000400/pool $PK/readouts $col)
dep="${ro%%:*}:${ro##*:}"
pk="--run-id $B --ckp 400 --config-path $(cfg $B) --runs-dir $RUNS --debug --readout $PK/readouts/${B}_readout_c.npz"
for s in 1 2 3 4; do
  sub pf_B400_$s "$dep" $IVS --experiment fade --fade-hold shadow --edit-target past_offset_8 --eligibility walking \
    --min-distance 4 --edit-state c --hold-steps 16 --follow-steps 16 --needs thirsty,hungry,fed --episodes 2500 \
    --intervene-prob 0.3 --collection-seed $((2010 + s)) $pk --readout-h $PK/readouts/${B}_readout_h.npz \
    --out-csv $IV/${B}_000400_path_fade_shard$s.csv >/dev/null
done
sub pr_B400_thirst12 "$dep" $IVS --experiment obs_patch --patch-steps 16 --patch-value 10 --edit-target water_offset \
  --eligibility pre_return --lead-steps 12 --replay --collection-seed 2020 $pk --follow-steps 24 \
  --needs thirsty,hungry,fed --episodes 8000 --intervene-prob 0.9 --out-csv $IV/${B}_000400_water_thirst_lead12.csv >/dev/null

# --- R.8: five seeds at 2,000, pools and read-outs ------------------------------------------------------------
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s
  col=$(collect col_s${s}_2000 $run 2000 $S5 2400 $B_AGES)
  readouts s${s}_2000 $run 2000 $S5/activations/episodes/${run}_002000/pool $S5/readouts $col >/dev/null
done

# --- I.1.c: Act 1 battery on seeds 4 and 5 at 2,000 (as seeds 2 and 3) -------------------------------------------
POS_INPUTS=c,obs,none,c+obs,c_shuffled+obs,path32_spawn
PATH_INPUTS=c,obs,obs_hist8,obs_hist16,none,c+obs_hist8,c_shuffled+obs_hist8,c+obs_hist16,c_shuffled+obs_hist16,path2,c+path2,c_shuffled+path2
for s in 4 5; do
  run=mt2_s64_structds_tiles0064_s$s; root=$W/trainlen_B_s${s}_$V; ep=$root/activations/episodes/${run}_002000/pool
  col=$(collect tc_s${s}_2000 $run 2000 $root 800 8,16,32,64)
  for age in 8 16 32; do
    sub tp${age}_s$s "$col" $PRB episode_probes --episodes-dir $ep --config-path $(cfg $run) --run-id $run --ckp 2000 \
      --record-set fixed --fixed-age $age --targets position,spawn_position,spawn_offset --inputs $POS_INPUTS \
      --models ridge_coord --split-seed 0 --refits 1 --queries-per-class 3 --query-dim 16 $MLP \
      --out-dir $root/probes/position/age_$age/${run}_002000 >/dev/null
  done
  for age in 16 32; do
    sub tm${age}_s$s "$col" $PRB memory_probes --episodes-dir $ep --config-path $(cfg $run) --run-id $run --ckp 2000 \
      --record-set fixed --fixed-age $age --targets past_offset_8,past_offset_16,home_water --inputs $PATH_INPUTS \
      --models ridge --patch-radius 3 --split-seed 0 --refits 1 --query-dim 16 $MLP \
      --out-dir $root/probes/path/age_$age/${run}_002000 >/dev/null
  done
done
echo "submitted $(wc -l < $JOBS) jobs (list: $JOBS): interventions $IV, peak $PK, seeds $S5" >&2
