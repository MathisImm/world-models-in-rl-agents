#!/bin/bash
# The trained agents at update 2,000 (TinyFat, CPU; 5 October). Decided 5 October: the main results come from the five
# seeds at 2,000; seed 1 at 5,000 is the longer-training check. Every design is the one used on B at 5,000
# (2026-10-05_ready_leaves.sh, the probe round), so the two can be compared directly.
#   Tier 1, B seeds 1-5 (pools and read-outs from 2026-10-05_peak_seeds_body.sh):
#     Act 1 battery (position family at ages 8-64; path offsets and remembered resources at 16-64 against 8/16/32-frame
#     buffers); Acts 2-3 core: water fade (8 shards), path fade (4), position edit held with sham (2) and released (1),
#     pre-return patches (thirst 12 steps before the turn, satiety 4 before), water observation patch (fed shown 10,
#     thirsty shown 95). Retention runs separately (2026-10-05_retention_seeds.sh).
#   Tier 2, the neighbours (structured 45, unstructured 64; seeds 1-5) and Original Hard (seeds 1-2):
#     collections to the standard and the Act 1 battery on every seed; on seed 1 read-outs and the core experiment
#     (neighbours: path fade and thirst pre-return; Original Hard: position edit, observation patch, returns).
# DRY=1 prints the commands instead of submitting.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
[[ -n "${DRY:-}" ]] || git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V" >&2
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; S5=$W/seeds2000_509ef6e; T2=$W/trained2000_$V; PR=$W/probe_round2000_$V; IV=$W/interventions/trained2000_$V
BE=$W/behaviour2000_$V
mkdir -p $T2/readouts $PR $IV $BE
JOBS=$IV/submitted_jobs.txt; : > $JOBS
MLP="--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"
POS_IN=c,obs,none,c+obs,c_shuffled+obs,path32_spawn
BUF=obs_hist8,c+obs_hist8,c_shuffled+obs_hist8,obs_hist16,c+obs_hist16,c_shuffled+obs_hist16,obs_hist32,c+obs_hist32,c_shuffled+obs_hist32
STD_AGES=8,16,24,31,32,64,128,256
IVS=scripts/cluster/mt2_intervene_tinyfat.slurm; PRB=scripts/cluster/mt2_probe_tinyfat.slurm
sub() {   # name dependency script args...; prints the job id
  local name=$1 dep=$2; shift 2
  if [[ -n "${DRY:-}" ]]; then echo "[$name${dep:+ after $dep}] $*" >&2; echo "$name" >> $JOBS; echo "$name"; return; fi
  local d=(); [[ -n "$dep" ]] && d=(--dependency=afterok:$dep)
  local j; j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 "${d[@]}" --job-name=$name "$@")
  echo "$name ${j%;*}" >> $JOBS; echo "${j%;*}"
}
battery() {  # tag run cfg pool dependency
  for age in 8 16 32 64; do
    sub tp${age}_$1 "$5" $PRB episode_probes --episodes-dir $4 --config-path $3 --run-id $2 --ckp 2000 --record-set fixed \
      --fixed-age $age --targets position,spawn_position,spawn_offset --inputs $POS_IN --split-seed 0 \
      --queries-per-class 3 --query-dim 16 --models ridge_coord --refits 1 $MLP \
      --out-dir $PR/position/age_$age/${2}_002000 >/dev/null
  done
  for age in 16 32 64; do
    local t=past_offset_8,past_offset_16,nearest_water,nearest_foliage
    (( age >= 32 )) && t=past_offset_8,past_offset_16,past_offset_32,nearest_water,nearest_foliage
    sub tm${age}_$1 "$5" $PRB memory_probes --episodes-dir $4 --config-path $3 --run-id $2 --ckp 2000 --record-set fixed \
      --fixed-age $age --targets $t --inputs c,obs,none,$BUF --models ridge --patch-radius 3 --split-seed 0 --refits 1 \
      --query-dim 16 $MLP --out-dir $PR/memory/age_$age/${2}_002000 >/dev/null
  done
}
readouts() {  # tag run cfg pool dependency; prints "c-job:h-job"
  local ids=()
  for inp in c h; do
    ids+=($(sub ro${inp}_$1 "$5" $PRB linear_readout --episodes-dir $4 --config-path $3 --run-id $2 --ckp 2000 \
      --split-seed 0 --record-set sampled --input $inp --seed 0 --extra-targets home_water \
      --out-csv $T2/readouts/${2}_readout_$inp.csv --save-readout $T2/readouts/${2}_readout_$inp.npz))
  done
  echo "${ids[0]}:${ids[1]}"
}
collect() {  # tag run cfg; prints the job id
  local c6=002000
  [[ -n "${DRY:-}" || -f $RUNS/$2/model_$c6.pt ]] || { echo "ERROR: $RUNS/$2/model_$c6.pt missing" >&2; exit 1; }
  [[ -e $T2/activations/episodes/${2}_$c6 ]] && { echo "ERROR: $T2 already holds ${2}_$c6" >&2; exit 1; }
  sub col_$1 "" scripts/cluster/mt2_collect_tinyfat.slurm $2 2000 $RUNS $3 $T2 2400 8 $STD_AGES 7 config 32
}
path_fade() {  # tag run cfg readout-dir dep seed0
  for s in 1 2 3 4; do
    sub pf_$1_$s "$5" $IVS --experiment fade --fade-hold shadow --edit-target past_offset_8 --eligibility walking \
      --min-distance 4 --edit-state c --hold-steps 16 --follow-steps 16 --needs thirsty,hungry,fed --episodes 2500 \
      --intervene-prob 0.3 --collection-seed $(( $6 + s )) --run-id $2 --ckp 2000 --config-path $3 --runs-dir $RUNS \
      --debug --readout $4/${2}_readout_c.npz --readout-h $4/${2}_readout_h.npz \
      --out-csv $IV/${2}_002000_path_fade_shard$s.csv >/dev/null
  done
}
prereturn() {  # tag run cfg readout-dir dep seed name lead value
  sub pr_$1_$7 "$5" $IVS --experiment obs_patch --patch-steps 16 --patch-value $9 --edit-target water_offset \
    --eligibility pre_return --lead-steps $8 --replay --collection-seed $6 --run-id $2 --ckp 2000 --config-path $3 \
    --runs-dir $RUNS --debug --readout $4/${2}_readout_c.npz --follow-steps 24 --needs thirsty,hungry,fed \
    --episodes 8000 --intervene-prob 0.9 --out-csv $IV/${2}_002000_$7.csv >/dev/null
}
obs_patch() {  # tag run cfg readout-dir dep seed0
  sub op_$1_fed "$5" $IVS --experiment obs_patch --needs fed --patch-value 10 --patch-steps 8 --follow-steps 16 \
    --episodes 1500 --intervene-prob 0.1 --collection-seed $(( $6 + 1 )) --run-id $2 --ckp 2000 --config-path $3 \
    --runs-dir $RUNS --debug --readout $4/${2}_readout_c.npz --out-csv $IV/${2}_002000_obs_fed_shown10.csv >/dev/null
  sub op_$1_thirsty "$5" $IVS --experiment obs_patch --needs thirsty --patch-value 95 --patch-steps 8 --follow-steps 16 \
    --episodes 2000 --intervene-prob 0.3 --collection-seed $(( $6 + 2 )) --run-id $2 --ckp 2000 --config-path $3 \
    --runs-dir $RUNS --debug --readout $4/${2}_readout_c.npz --out-csv $IV/${2}_002000_obs_thirsty_shown95.csv >/dev/null
}
position_edit() {  # tag run cfg readout-dir dep seed0
  for s in 1 2; do
    sub pe_$1_held$s "$5" $IVS --experiment edit --edit-target position --eligibility nearest_water --min-distance 4 \
      --shift-cells 12 --needs thirsty,hungry,fed --edit-state c --hold-steps 16 --sham-hold --follow-steps 32 \
      --episodes 1500 --intervene-prob 0.05 --collection-seed $(( $6 + s )) --run-id $2 --ckp 2000 --config-path $3 \
      --runs-dir $RUNS --debug --readout $4/${2}_readout_c.npz --readout-h $4/${2}_readout_h.npz \
      --out-csv $IV/${2}_002000_position_hold16_shard$s.csv >/dev/null
  done
  sub pe_$1_release "$5" $IVS --experiment edit --edit-target position --eligibility nearest_water --min-distance 4 \
    --shift-cells 12 --needs thirsty,hungry,fed --edit-state c --hold-steps 0 --follow-steps 32 --episodes 1500 \
    --intervene-prob 0.05 --collection-seed $(( $6 + 3 )) --run-id $2 --ckp 2000 --config-path $3 --runs-dir $RUNS \
    --debug --readout $4/${2}_readout_c.npz --readout-h $4/${2}_readout_h.npz \
    --out-csv $IV/${2}_002000_position_hold0.csv >/dev/null
}

# --- Tier 1: B, seeds 1-5 -------------------------------------------------------------------------------------
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml; ep=$S5/activations/episodes/${run}_002000/pool
  ro=$S5/readouts; base=$((3000 + 100 * s))
  [[ -n "${DRY:-}" || ( -d $ep && -f $ro/${run}_readout_c.npz && -f $ro/${run}_readout_h.npz ) ]] || {
    echo "ERROR: pool or read-outs missing for $run" >&2; exit 1; }
  battery B$s $run $cfg $ep ""
  for k in 1 2 3 4 5 6 7 8; do
    sub wf_B${s}_$k "" $IVS --experiment fade --fade-hold shadow --edit-state c --hold-steps 16 --follow-steps 16 \
      --edit-target water_offset --eligibility nearest_water --min-distance 4 --max-distance 8 --require-approach \
      --needs thirsty --episodes 2500 --intervene-prob 0.9 --collection-seed $((base + k)) --run-id $run --ckp 2000 \
      --config-path $cfg --runs-dir $RUNS --debug --readout $ro/${run}_readout_c.npz --readout-h $ro/${run}_readout_h.npz \
      --out-csv $IV/${run}_002000_fade_thirsty_shard$k.csv >/dev/null
  done
  path_fade B$s $run $cfg $ro "" $((base + 10))
  position_edit B$s $run $cfg $ro "" $((base + 20))
  prereturn B$s $run $cfg $ro "" $((base + 31)) water_thirst_lead12 12 10
  prereturn B$s $run $cfg $ro "" $((base + 32)) water_satiety_lead4 4 95
  obs_patch B$s $run $cfg $ro "" $((base + 40))
done

# --- Tier 2: neighbours (seeds 1-5) and Original Hard (seeds 1-2) ---------------------------------------------
for spec in structds_tiles0045:s45:sweep64:5:4100 unstr_tiles0064:u64:sweep64:5:4200; do
  IFS=: read map tag set nseeds seed0 <<< "$spec"
  for s in $(seq 1 $nseeds); do
    run=mt2_s64_${map}_s$s; cfg=configs/mt2/$set/$run.yaml; ep=$T2/activations/episodes/${run}_002000/pool
    col=$(collect ${tag}s$s $run $cfg)
    battery ${tag}s$s $run $cfg $ep $col
    if (( s == 1 )); then
      ro=$(readouts ${tag}s1 $run $cfg $ep $col); dep="${ro%%:*}:${ro##*:}"
      path_fade ${tag}s1 $run $cfg $T2/readouts "$dep" $seed0
      prereturn ${tag}s1 $run $cfg $T2/readouts "$dep" $((seed0 + 50)) water_thirst_lead12 12 10
    fi
  done
done
for s in 1 2; do
  run=mt2_t1_orig_hard_h64_s$s; cfg=configs/mt2/table1/$run.yaml; ep=$T2/activations/episodes/${run}_002000/pool
  col=$(collect hard$s $run $cfg)
  battery hard$s $run $cfg $ep $col
  if (( s == 1 )); then
    ro=$(readouts hard1 $run $cfg $ep $col); dep="${ro%%:*}:${ro##*:}"
    position_edit hard1 $run $cfg $T2/readouts "$dep" 5000
    obs_patch hard1 $run $cfg $T2/readouts "$dep" 5010
    exc=$(sub exc_hard1 "$col" $PRB behaviour --episodes-dir $ep --run-id $run --ckp 2000 --design excursions \
          --min-distance 4 --margin 2 --choice-every 2 --horizon 8 --low-level 40 --high-level 70 --seed 0 \
          --out-csv $BE/${run}_002000_excursions.csv)
    sub oa_hard1 "$exc" scripts/cluster/mt2_analysis_tinyfat.slurm outbound_avoidance.py --episodes-dir $ep \
      --trips $BE/${run}_002000_excursions_trips.csv >/dev/null
  fi
done
echo "submitted $(wc -l < $JOBS) jobs (list: $JOBS): probes $PR, interventions $IV, pools $T2, behaviour $BE" >&2
