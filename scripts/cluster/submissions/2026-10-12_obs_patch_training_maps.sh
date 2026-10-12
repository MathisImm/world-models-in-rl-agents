#!/bin/bash
# The observation patch over training on the networks of Fig. 2d (TinyFat, CPU; 12 October; results tree III.2.e). Fig.
# 4d is to show whether the body steers the use of memory as soon as the memory exists, on every map; the pre-return
# needs returns, which are rare early and on the unstructured maps, so the any-moment observation patch (same
# eligibility everywhere: a remembered water out of view) is used: thirst shown to fed agents (water value 10) and
# satiety shown to thirsty agents (95), the protocol of 2026-10-05_trained_2000.sh (obs_patch), on four maps, seeds
# 1-3, updates 25, 50, 100, 200, 400, 1,000 and 2,000. Already run: structured 64 at 2,000 (trained2000_fa99519).
# Read-outs: on the training-curve pools from use_training_maps_cf25f6a (waiting for those jobs where they have not
# finished), fitted here for structured 64 at 200, 400 and 1,000, and the update-2,000 read-outs of the neighbours.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; RO=$W/obs_training_maps_$V/readouts; IV=$W/interventions/obs_training_maps_$V; UT=$W/use_training_maps_cf25f6a/readouts
UTJ=$W/interventions/use_training_maps_cf25f6a/submitted_jobs.txt
mkdir -p "$RO" "$IV"
[[ -f $UTJ ]] || { echo "ERROR: $UTJ missing" >&2; exit 1; }
JOBS=$IV/submitted_jobs.txt; : > "$JOBS"
PRB=scripts/cluster/mt2_probe_tinyfat.slurm; IVS=scripts/cluster/mt2_intervene_tinyfat.slurm
sub() {   # name dependency script args...; prints the job id
  local name=$1 dep=$2; shift 2
  local d=(); [[ -n "$dep" ]] && d=(--dependency=afterok:$dep)
  local j; j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 "${d[@]}" --job-name=$name "$@")
  echo "$name ${j%;*}" >> "$JOBS"; echo "${j%;*}"
}
root_of() {
  case $1 in
    B)   if (( $2 == 1 )); then echo $W/trainlen_B_dba2c7b; else echo $W/trainlen_B_s$2_71652ec; fi ;;
    s45) echo $W/trainlen_s45_s$2_6e21b70 ;;
    u64) echo $W/trainlen_u64_s$2_f9d5585 ;;
    u45) echo $W/trainlen_u45_s$2_ed2d0d5 ;;
  esac
}
n=0
for spec in "B structds_tiles0064 25,50,100,200,400,1000" "s45 structds_tiles0045 25,50,100,200,400,1000,2000" \
            "u64 unstr_tiles0064 25,50,100,200,400,1000,2000" "u45 unstr_tiles0045 25,50,100,200,400,1000,2000"; do
  read -r tag map ckps <<< "$spec"
  for s in 1 2 3; do
    run=mt2_s64_${map}_s$s; cfg=configs/mt2/sweep64/$run.yaml
    for ckp in ${ckps//,/ }; do
      c6=$(printf %06d $ckp); dep=""
      [[ -f $RUNS/$run/model_$c6.pt && -f $cfg ]] || { echo "ERROR: checkpoint or config missing for $run at $ckp" >&2; exit 1; }
      if (( ckp == 2000 )); then
        if [[ $tag != u45 && $s == 1 ]]; then ro=$W/trained2000_fa99519/readouts/${run}_readout_c.npz
        else ro=$W/neighbours_use_a778386/readouts/${run}_readout_c.npz; fi
        [[ -f $ro ]] || { echo "ERROR: $ro missing" >&2; exit 1; }
      elif [[ $tag == B && $ckp -ge 200 ]]; then
        ep=$(root_of $tag $s)/activations/episodes/${run}_$c6/pool
        [[ -d $ep ]] || { echo "ERROR: $ep missing" >&2; exit 1; }
        dep=$(sub roc_ob_${tag}s${s}_$ckp "" $PRB linear_readout --episodes-dir $ep --config-path $cfg --run-id $run --ckp $ckp \
          --split-seed 0 --record-set sampled --input c --seed 0 --extra-targets home_water \
          --out-csv $RO/${run}_${c6}_readout_c.csv --save-readout $RO/${run}_${c6}_readout_c.npz)
        n=$((n + 1)); ro=$RO/${run}_${c6}_readout_c.npz
      else
        ro=$UT/${run}_${c6}_readout_c.npz
        if [[ ! -f $ro ]]; then
          dep=$(awk -v j="roc_${tag}s${s}_$ckp" '$1 == j {print $2}' "$UTJ")
          [[ -n $dep ]] || { echo "ERROR: no read-out job roc_${tag}s${s}_$ckp in $UTJ" >&2; exit 1; }
        fi
      fi
      sub op_${tag}s${s}_${ckp}_fed "$dep" $IVS --experiment obs_patch --needs fed --patch-value 10 --patch-steps 8 \
        --follow-steps 16 --episodes 1500 --intervene-prob 0.1 --collection-seed $((8000 + 10 * s + 1)) --run-id $run \
        --ckp $ckp --config-path $cfg --runs-dir $RUNS --debug --readout $ro --out-csv $IV/${run}_${c6}_obs_fed_shown10.csv >/dev/null
      sub op_${tag}s${s}_${ckp}_thirsty "$dep" $IVS --experiment obs_patch --needs thirsty --patch-value 95 --patch-steps 8 \
        --follow-steps 16 --episodes 2000 --intervene-prob 0.3 --collection-seed $((8000 + 10 * s + 2)) --run-id $run \
        --ckp $ckp --config-path $cfg --runs-dir $RUNS --debug --readout $ro --out-csv $IV/${run}_${c6}_obs_thirsty_shown95.csv >/dev/null
      n=$((n + 2))
    done
  done
done
echo "submitted $n jobs -> $IV"
