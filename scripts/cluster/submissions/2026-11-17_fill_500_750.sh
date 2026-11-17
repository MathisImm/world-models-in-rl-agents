#!/bin/bash
# Fills updates 500 and 750 in the two over-training intervention runs (17 November): the path fade of Fig. 3d
# (2026-10-12_use_over_training_maps.sh, results tree II.1.f) and retention of Fig. 4e
# (2026-10-12_retention_training_maps.sh, R.11) ran on 25, 50, 100, 200, 400, 1,000 and 2,000 only, so neither can
# place a change between 400 and 1,000, where the probes of Fig. 2d (every checkpoint) show the path code falling as
# the home routine forms. Same networks (four maps, seeds 1-3, the training-curve pools of Fig. 2d), same protocols
# and seeds, TinyFat only (each chain read-out -> fade / retention stays on one cluster):
#   per network and checkpoint, the c and h read-outs (linear_readout, home_water as extra target, as the use run);
#   the path fade (4 shards x 2,500 episodes, collection seeds 7000 + 10 s + k, as the use run);
#   the retention replay on the c read-out (age 16, horizons 1-16, five targets, as the retention run).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; OUT=$W/fill_500_750_$V; RO=$OUT/readouts; IV=$OUT/path_fade; RT=$OUT/retention
[[ ! -e $OUT/submitted_jobs.txt ]] || { echo "ERROR: $OUT already submitted" >&2; exit 1; }
mkdir -p "$RO" "$IV" "$RT"
JOBS=$OUT/submitted_jobs.txt; : > "$JOBS"
PRB=scripts/cluster/mt2_probe_tinyfat.slurm; IVS=scripts/cluster/mt2_intervene_tinyfat.slurm
AN=scripts/cluster/mt2_analysis_tinyfat.slurm
TARGETS=home_water,nearest_water,nearest_foliage,past_offset_8,position
sub() {   # name dependency script args...; prints the job id
  local name=$1 dep=$2; shift 2
  local d=(); [[ -n "$dep" ]] && d=(--dependency=afterok:$dep)
  local j; j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 "${d[@]}" --job-name=$name "$@")
  echo "$name ${j%;*}" >> "$JOBS"; echo "${j%;*}"
}
root_of() {  # tag seed -> the training-curve root of that network
  case $1 in
    B)   if (( $2 == 1 )); then echo $W/trainlen_B_dba2c7b; else echo $W/trainlen_B_s$2_71652ec; fi ;;
    s45) echo $W/trainlen_s45_s$2_6e21b70 ;;
    u64) echo $W/trainlen_u64_s$2_f9d5585 ;;
    u45) echo $W/trainlen_u45_s$2_ed2d0d5 ;;
  esac
}
SPECS=("B structds_tiles0064" "s45 structds_tiles0045" "u64 unstr_tiles0064" "u45 unstr_tiles0045")
# every input checked before any job is submitted
for spec in "${SPECS[@]}"; do
  read -r tag map <<< "$spec"
  for s in 1 2 3; do
    run=mt2_s64_${map}_s$s; cfg=configs/mt2/sweep64/$run.yaml
    for ckp in 500 750; do
      c6=$(printf %06d $ckp); ep=$(root_of $tag $s)/activations/episodes/${run}_$c6/pool
      [[ -d $ep && -f $cfg && -f $RUNS/$run/model_$c6.pt ]] || { echo "ERROR: pool, config or checkpoint missing for $run at $ckp" >&2; exit 1; }
    done
  done
done
n=0
for spec in "${SPECS[@]}"; do
  read -r tag map <<< "$spec"
  for s in 1 2 3; do
    run=mt2_s64_${map}_s$s; cfg=configs/mt2/sweep64/$run.yaml
    for ckp in 500 750; do
      c6=$(printf %06d $ckp); ep=$(root_of $tag $s)/activations/episodes/${run}_$c6/pool
      ids=()
      for inp in c h; do
        ids+=($(sub ro${inp}_${tag}s${s}_$ckp "" $PRB linear_readout --episodes-dir $ep --config-path $cfg --run-id $run \
          --ckp $ckp --split-seed 0 --record-set sampled --input $inp --seed 0 --extra-targets home_water \
          --out-csv $RO/${run}_${c6}_readout_$inp.csv --save-readout $RO/${run}_${c6}_readout_$inp.npz))
        n=$((n + 1))
      done
      for k in 1 2 3 4; do
        sub pt_${tag}s${s}_${ckp}_$k "${ids[0]}:${ids[1]}" $IVS --experiment fade --fade-hold shadow --edit-target past_offset_8 \
          --eligibility walking --min-distance 4 --edit-state c --hold-steps 16 --follow-steps 16 --needs thirsty,hungry,fed \
          --episodes 2500 --intervene-prob 0.3 --collection-seed $((7000 + 10 * s + k)) --run-id $run --ckp $ckp \
          --config-path $cfg --runs-dir $RUNS --debug --readout $RO/${run}_${c6}_readout_c.npz \
          --readout-h $RO/${run}_${c6}_readout_h.npz --out-csv $IV/${run}_${c6}_path_fade_shard$k.csv >/dev/null
        n=$((n + 1))
      done
      sub rt_${tag}s${s}_$ckp "${ids[0]}" $AN retention_replay.py --episodes-dir $ep --checkpoint $RUNS/$run/model_$c6.pt \
        --readout $RO/${run}_${c6}_readout_c.npz --targets $TARGETS --fixed-age 16 --horizons 1,4,8,16 \
        --out-csv $RT/${run}_${c6}_age16.csv >/dev/null
      n=$((n + 1))
    done
  done
done
echo "submitted $n jobs -> $OUT"
