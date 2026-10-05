#!/bin/bash
# The "ready" leaves of the final-results tree (ledger: progress.html), 5 October, TinyFat (CPU).
#   II.1.b / II.2.b / II.3.b  path fade, water fade, position edit (held with sham, and a released single write) on B
#   III.1.b / III.2.b         pre-return patches (the eight pilot variants) and the water observation patch on B
#   II.6 / III.1.c            neighbours (structured 45, unstructured 64): path fade and the thirst pre-return patch
#   I.4.b                     returns on B: excursions, then outbound avoidance on its trips
#   L2.3 / III.3.c            width: Act 1 battery and retention on the seven 256-unit sweep twins
#   L2.4                      training horizon: Act 1 battery on the BPTT-16 pilot and its BPTT-8 base, both collected
#                             at update 2,700 (the base stopped at 2,725 and its old pool ends at age 31)
# Every design is the pilots' (2026-10-04/05 submissions): same arms, holds, eligibility, follow window and dose rule.
# DRY=1 prints the commands (one per line, the slurm script name first) instead of submitting.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
[[ -n "${DRY:-}" ]] || git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V" >&2
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; RO=$W/readouts_dba2c7b; IV=$W/interventions/confirm_$V; BE=$W/behaviour_confirm_$V
PR=$W/probe_round_$V; RET=$W/retention_width_$V
mkdir -p $IV $BE $PR $RET
MLP="--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"
JOBS=$IV/submitted_jobs.txt; : > $JOBS
sub() {   # name dependency script args...; prints the job id
  local name=$1 dep=$2; shift 2
  if [[ -n "${DRY:-}" ]]; then echo "[$name${dep:+ after $dep}] $*" >&2; echo "$name" >> $JOBS; echo "$name"; return; fi
  local d=(); [[ -n "$dep" ]] && d=(--dependency=afterok:$dep)
  local j; j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 "${d[@]}" --job-name=$name "$@")
  echo "$name ${j%;*}" >> $JOBS; echo "${j%;*}"
}
common() {  # run ckp set
  echo "--run-id $1 --ckp $2 --config-path configs/mt2/$3/$1.yaml --runs-dir $RUNS --debug --readout $RO/$1_readout_c.npz"
}
B=mt2_s64_structds_tiles0064_s1
IVS=scripts/cluster/mt2_intervene_tinyfat.slurm

path_fade() {  # run tag seed0 shards
  for s in $(seq 1 $4); do
    sub pf_${2}_$s "" $IVS --experiment fade --fade-hold shadow --edit-target past_offset_8 --eligibility walking \
      --min-distance 4 --edit-state c --hold-steps 16 --follow-steps 16 --needs thirsty,hungry,fed --episodes 2500 \
      --intervene-prob 0.3 --collection-seed $(( $3 + s )) $(common $1 5000 sweep64) --readout-h $RO/$1_readout_h.npz \
      --out-csv $IV/${1}_path_fade_shard$s.csv >/dev/null
  done
}
prereturn() {  # run tag seed name target lead value
  sub pr_${2}_$4 "" $IVS --experiment obs_patch --patch-steps 16 --patch-value $7 --edit-target $5 \
    --eligibility pre_return --lead-steps $6 --replay --collection-seed $3 $(common $1 5000 sweep64) --follow-steps 24 \
    --needs thirsty,hungry,fed --episodes 8000 --intervene-prob 0.9 --out-csv $IV/${1}_$4.csv >/dev/null
}

# --- B: Acts 2 and 3 -------------------------------------------------------------------------------------------
for s in 1 2 3 4 5 6 7 8; do
  sub wf_B_$s "" $IVS --experiment fade --fade-hold shadow --edit-state c --hold-steps 16 --follow-steps 16 \
    --edit-target water_offset --eligibility nearest_water --min-distance 4 --max-distance 8 --require-approach \
    --needs thirsty --episodes 2500 --intervene-prob 0.9 --collection-seed $((1000 + s)) $(common $B 5000 sweep64) \
    --readout-h $RO/${B}_readout_h.npz --out-csv $IV/${B}_fade_thirsty_shard$s.csv >/dev/null
done
path_fade $B B 1010 4
for s in 1 2; do
  sub pe_B_held$s "" $IVS --experiment edit --edit-target position --eligibility nearest_water --min-distance 4 \
    --shift-cells 12 --needs thirsty,hungry,fed --edit-state c --hold-steps 16 --sham-hold --follow-steps 32 \
    --episodes 1500 --intervene-prob 0.05 --collection-seed $((1020 + s)) $(common $B 5000 sweep64) \
    --readout-h $RO/${B}_readout_h.npz --out-csv $IV/${B}_position_hold16_shard$s.csv >/dev/null
done
sub pe_B_release "" $IVS --experiment edit --edit-target position --eligibility nearest_water --min-distance 4 \
  --shift-cells 12 --needs thirsty,hungry,fed --edit-state c --hold-steps 0 --follow-steps 32 --episodes 1500 \
  --intervene-prob 0.05 --collection-seed 1023 $(common $B 5000 sweep64) --readout-h $RO/${B}_readout_h.npz \
  --out-csv $IV/${B}_position_hold0.csv >/dev/null
prereturn $B B 1031 water_thirst_lead4 water_offset 4 10
prereturn $B B 1032 water_thirst_lead12 water_offset 12 10
prereturn $B B 1033 water_satiety_lead4 water_offset 4 95
prereturn $B B 1034 water_satiety_lead12 water_offset 12 95
prereturn $B B 1035 water_abort_after4 water_offset -4 95
prereturn $B B 1036 water_abort_after8 water_offset -8 95
prereturn $B B 1037 foliage_hunger foliage_offset 4 10
prereturn $B B 1038 foliage_satiety foliage_offset 4 95
sub op_B_fed "" $IVS --experiment obs_patch --needs fed --patch-value 10 --patch-steps 8 --follow-steps 16 \
  --episodes 1500 --intervene-prob 0.1 --collection-seed 1041 $(common $B 5000 sweep64) \
  --out-csv $IV/${B}_obs_fed_shown10.csv >/dev/null
sub op_B_thirsty "" $IVS --experiment obs_patch --needs thirsty --patch-value 95 --patch-steps 8 --follow-steps 16 \
  --episodes 2000 --intervene-prob 0.3 --collection-seed 1042 $(common $B 5000 sweep64) \
  --out-csv $IV/${B}_obs_thirsty_shown95.csv >/dev/null

# --- neighbours: path fade and the thirst pre-return patch ---------------------------------------------------
for spec in mt2_s64_structds_tiles0045_s1:s45:1100 mt2_s64_unstr_tiles0064_s1:u64:1200; do
  IFS=: read run tag seed <<< "$spec"
  path_fade $run $tag $seed 4
  prereturn $run $tag $((seed + 50)) water_thirst_lead12 water_offset 12 10
done

# --- returns on B ----------------------------------------------------------------------------------------------
BP=$W/sweep64/activations/episodes/${B}_005000/pool
exc=$(sub exc_B "" scripts/cluster/mt2_probe_tinyfat.slurm behaviour --episodes-dir $BP --run-id $B --ckp 5000 \
      --design excursions --min-distance 4 --margin 2 --choice-every 2 --horizon 8 --low-level 40 --high-level 70 \
      --seed 0 --out-csv $BE/${B}_005000_excursions.csv)
sub oa_B "$exc" scripts/cluster/mt2_analysis_tinyfat.slurm outbound_avoidance.py --episodes-dir $BP \
  --trips $BE/${B}_005000_excursions_trips.csv >/dev/null

# --- width and training horizon: the Act 1 battery; retention on the width twins ---------------------------------
BUF=obs_hist8,c+obs_hist8,c_shuffled+obs_hist8,obs_hist16,c+obs_hist16,c_shuffled+obs_hist16,obs_hist32,c+obs_hist32,c_shuffled+obs_hist32
battery() {  # run set pool tag ckp dependency
  local run=$1 set=$2 ep=$3 tag=$4 cfg=configs/mt2/$2/$1.yaml
  for age in 8 16 32 64; do
    sub wp${age}_$tag "$6" scripts/cluster/mt2_probe_tinyfat.slurm episode_probes --episodes-dir $ep --config-path $cfg \
      --run-id $run --ckp $5 --record-set fixed --fixed-age $age --targets position,spawn_position,spawn_offset \
      --inputs c,obs,none,c+obs,c_shuffled+obs,path32_spawn --split-seed 0 --queries-per-class 3 --query-dim 16 \
      --models ridge_coord --refits 1 $MLP --out-dir $PR/$tag/position/age_$age/${run} >/dev/null
  done
  for age in 16 32 64; do
    local t=past_offset_8,past_offset_16,nearest_water,nearest_foliage
    (( age >= 32 )) && t=past_offset_8,past_offset_16,past_offset_32,nearest_water,nearest_foliage
    sub wm${age}_$tag "$6" scripts/cluster/mt2_probe_tinyfat.slurm memory_probes --episodes-dir $ep --config-path $cfg \
      --run-id $run --ckp $5 --record-set fixed --fixed-age $age --targets $t \
      --inputs c,obs,none,$BUF \
      --models ridge --patch-radius 3 --split-seed 0 --refits 1 --query-dim 16 $MLP \
      --out-dir $PR/$tag/memory/age_$age/${run} >/dev/null
  done
}
for run in mt2_s64_structds_regrow0125_h256_s1 mt2_s64_structds_regrow2000_h256_s1 mt2_s64_structds_tiles0016_h256_s1 \
           mt2_s64_structds_tiles0064_h256_s1 mt2_s64_unstr_regrow2000_h256_s1 mt2_s64_unstr_tiles0016_h256_s1 \
           mt2_s64_unstr_tiles0256_h256_s1; do
  ep=$W/arch_4ed59e7/activations/episodes/${run}_005000/pool
  tag=w_$(echo $run | sed -E 's/mt2_s64_//; s/_h256_s1//')
  battery $run sweep64 $ep $tag 5000 ""
  ro=$(sub ro_$tag "" scripts/cluster/mt2_probe_tinyfat.slurm linear_readout --episodes-dir $ep \
       --config-path configs/mt2/sweep64/$run.yaml --run-id $run --ckp 5000 --split-seed 0 --record-set sampled \
       --input c --seed 0 --out-csv $RET/${run}_readout_c.csv --save-readout $RET/${run}_readout_c.npz)
  sub rr_$tag "$ro" scripts/cluster/mt2_analysis_tinyfat.slurm retention_replay.py --episodes-dir $ep \
    --checkpoint $RUNS/$run/model_005000.pt --readout $RET/${run}_readout_c.npz --fixed-age 16 \
    --horizons 1,4,8,16 --out-csv $RET/${run}_age16.csv >/dev/null
done
BR=$W/bptt_$V
for run in pilot_m96_struct_bptt16_s1 pilot_m96_struct_tiles0150_s1; do
  [[ -f $RUNS/$run/model_002700.pt ]] || { echo "ERROR: $RUNS/$run/model_002700.pt missing" >&2; exit 1; }
  [[ -e $BR/activations/episodes/${run}_002700 ]] && { echo "ERROR: $BR already holds ${run}_002700" >&2; exit 1; }
  tag=$([[ $run == *bptt16* ]] && echo bptt16 || echo bptt8)
  col=$(sub col_$tag "" scripts/cluster/mt2_collect_tinyfat.slurm $run 2700 $RUNS configs/mt2/pilot/$run.yaml $BR \
        2400 8 8,16,32,64,128,256,512,1024 7 config 32)
  battery $run pilot $BR/activations/episodes/${run}_002700/pool $tag 2700 "$col"
done
echo "submitted $(wc -l < $JOBS) jobs (list: $JOBS): interventions $IV, behaviour $BE, probes $PR, retention $RET" >&2
