#!/bin/bash
# Pre-return design A (TinyFat, CPU; 8 October; results tree III.1.c, III.1.h). Decided 8 October after seed 1 of the
# neighbours showed a map difference in the thirst response (thirst sends agents outward instead of home): one design
# on every map at update 2,000 -
#   core, seeds 1-5 of B, structured 45 and unstructured 64: thirst 12 steps before the turn, thirst 4 before,
#     satiety 4 before (what the claims rest on);
#   full set of eight variants, seed 1 of every map (appendix).
# Already run: B seeds 1-5 thirst 12 and satiety 4 (2026-10-05_trained_2000.sh); the neighbours' seed-1 full set
# (2026-10-05_trained_2000.sh, 2026-10-06_prereturn_neighbours.sh). This adds:
#   B: thirst 4 on seeds 1-5; satiety 12, abort after 4 and 8, foliage hunger and satiety on seed 1;
#   neighbours seeds 2-5: the c and h read-outs at 2,000 (pools from 2026-10-05_trained_2000.sh), then the three core
#     variants.
# Designs as in 2026-10-06_prereturn_neighbours.sh. Collection seeds 7000-7299 (unused before). One cluster, so the
# interventions can wait on the read-outs. DRY=1 prints the commands instead of submitting.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
[[ -n "${DRY:-}" ]] || git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V" >&2
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; S5=$W/seeds2000_509ef6e; T2=$W/trained2000_fa99519; RO=$W/prereturn_core_$V/readouts
IV=$W/interventions/prereturn_core_$V
mkdir -p $RO $IV
JOBS=$IV/submitted_jobs.txt; : > $JOBS
IVS=scripts/cluster/mt2_intervene_tinyfat.slurm; PRB=scripts/cluster/mt2_probe_tinyfat.slurm
sub() {   # name dependency script args...; prints the job id
  local name=$1 dep=$2; shift 2
  if [[ -n "${DRY:-}" ]]; then echo "[$name${dep:+ after $dep}] $*" >&2; echo "$name" >> $JOBS; echo "$name"; return; fi
  local d=(); [[ -n "$dep" ]] && d=(--dependency=afterok:$dep)
  local j; j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 "${d[@]}" --job-name=$name "$@")
  echo "$name ${j%;*}" >> $JOBS; echo "${j%;*}"
}
readouts() {  # tag run cfg pool; prints "c-job:h-job"
  local ids=()
  for inp in c h; do
    ids+=($(sub ro${inp}_$1 "" $PRB linear_readout --episodes-dir $4 --config-path $3 --run-id $2 --ckp 2000 \
      --split-seed 0 --record-set sampled --input $inp --seed 0 --extra-targets home_water \
      --out-csv $RO/${2}_readout_$inp.csv --save-readout $RO/${2}_readout_$inp.npz))
  done
  echo "${ids[0]}:${ids[1]}"
}
prereturn() {  # tag run cfg readout-dir dep seed name target lead value
  [[ -e $IV/${2}_002000_$7.csv ]] && { echo "ERROR: $IV/${2}_002000_$7.csv exists" >&2; exit 1; }
  sub pr_$1_$7 "$5" $IVS --experiment obs_patch --patch-steps 16 --patch-value ${10} --edit-target $8 \
    --eligibility pre_return --lead-steps $9 --replay --collection-seed $6 --run-id $2 --ckp 2000 --config-path $3 \
    --runs-dir $RUNS --debug --readout $4/${2}_readout_c.npz --follow-steps 24 --needs thirsty,hungry,fed \
    --episodes 8000 --intervene-prob 0.9 --out-csv $IV/${2}_002000_$7.csv >/dev/null
}
CORE="water_thirst_lead12:water_offset:12:10 water_thirst_lead4:water_offset:4:10 water_satiety_lead4:water_offset:4:95"
REST="water_satiety_lead12:water_offset:12:95 water_abort_after4:water_offset:-4:95 water_abort_after8:water_offset:-8:95
      foliage_hunger:foliage_offset:4:10 foliage_satiety:foliage_offset:4:95"

# --- B: thirst 4 on seeds 1-5, the rest of the full set on seed 1 (read-outs from 2026-10-05_peak_seeds_body.sh) ---
for s in 1 2 3 4 5; do
  run=mt2_s64_structds_tiles0064_s$s; cfg=configs/mt2/sweep64/$run.yaml
  [[ -n "${DRY:-}" || -f $S5/readouts/${run}_readout_c.npz ]] || { echo "ERROR: read-out missing for $run" >&2; exit 1; }
  prereturn B$s $run $cfg $S5/readouts "" $((7000 + 10 * s + 1)) water_thirst_lead4 water_offset 4 10
  if (( s == 1 )); then
    k=1
    for v in $REST; do
      IFS=: read name target lead value <<< "$v"; k=$((k + 1))
      prereturn B1 $run $cfg $S5/readouts "" $((7000 + 10 * s + k)) $name $target $lead $value
    done
  fi
done

# --- Neighbours, seeds 2-5: read-outs, then the core -----------------------------------------------------------
for spec in structds_tiles0045:s45:7100 unstr_tiles0064:u64:7200; do
  IFS=: read map tag seed0 <<< "$spec"
  for s in 2 3 4 5; do
    run=mt2_s64_${map}_s$s; cfg=configs/mt2/sweep64/$run.yaml; ep=$T2/activations/episodes/${run}_002000/pool
    [[ -n "${DRY:-}" || -d $ep ]] || { echo "ERROR: pool missing for $run" >&2; exit 1; }
    ro=$(readouts ${tag}s$s $run $cfg $ep); dep="${ro%%:*}:${ro##*:}"
    k=0
    for v in $CORE; do
      IFS=: read name target lead value <<< "$v"; k=$((k + 1))
      prereturn ${tag}s$s $run $cfg $RO "$dep" $((seed0 + 10 * s + k)) $name $target $lead $value
    done
  done
done
echo "submitted $(wc -l < $JOBS) jobs (list: $JOBS): read-outs $RO, interventions $IV" >&2
