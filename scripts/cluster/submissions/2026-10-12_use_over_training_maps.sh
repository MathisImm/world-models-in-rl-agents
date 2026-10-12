#!/bin/bash
# The path fade over training on the networks of Fig. 2d (TinyFat, CPU; 12 October; results tree II.1.f). Fig. 3d
# showed the trace's use over training on structured 64 at updates 200-2,000 only; Fig. 2d shows the memory forming by
# 50-100 and peaking at 100-250, on four maps, seeds 1-3. This runs the path fade (with its rotated arm) on the same
# networks and checkpoints 25, 50, 100, 200, 400, 1,000 and 2,000, so memory and use are measured on the same agents:
# is the trace used as soon as it can be decoded? Already run and not repeated: structured 64 seeds 1-3 at 200, 400,
# 1,000 and 2,000 (trainlen_use_f833075, peak_B200_3bb7060, peak_body_509ef6e, update1000_fades_9fd6905,
# trained2000_fa99519) and the neighbours at 2,000 (trained2000_fa99519, neighbours_use_a778386). Each network and
# checkpoint: the c and h read-outs on its training-curve pool, then the B protocol's path fade (shadow hold, 16 steps,
# walking agents 4+ tiles from the target, thirsty, hungry and fed, 4 shards x 2,500 episodes).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; RO=$W/use_training_maps_$V/readouts; IV=$W/interventions/use_training_maps_$V
mkdir -p "$RO" "$IV"
JOBS=$IV/submitted_jobs.txt; : > "$JOBS"
PRB=scripts/cluster/mt2_probe_tinyfat.slurm; IVS=scripts/cluster/mt2_intervene_tinyfat.slurm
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
n=0
for spec in "B structds_tiles0064 25,50,100" "s45 structds_tiles0045 25,50,100,200,400,1000" \
            "u64 unstr_tiles0064 25,50,100,200,400,1000" "u45 unstr_tiles0045 25,50,100,200,400,1000"; do
  read -r tag map ckps <<< "$spec"
  for s in 1 2 3; do
    run=mt2_s64_${map}_s$s; cfg=configs/mt2/sweep64/$run.yaml; root=$(root_of $tag $s)
    for ckp in ${ckps//,/ }; do
      c6=$(printf %06d $ckp); ep=$root/activations/episodes/${run}_$c6/pool
      [[ -d $ep && -f $cfg && -f $RUNS/$run/model_$c6.pt ]] || { echo "ERROR: pool, config or checkpoint missing for $run at $ckp" >&2; exit 1; }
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
    done
  done
done
echo "submitted $n jobs: read-outs -> $RO, fades -> $IV"
