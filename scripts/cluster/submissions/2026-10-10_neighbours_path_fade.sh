#!/bin/bash
# The path fade on the neighbours, five seeds each (TinyFat, CPU; 10 October; results tree II.1.d). At 2,000 the path
# fade ran on B seeds 1-5 and on structured 45 and unstructured 64 seed 1 only (2026-10-05_trained_2000.sh, "level with
# B"). For a between-maps panel in Fig. 3 that mirrors Fig. 2e (four maps, five seeds) this adds structured 45 and
# unstructured 64 seeds 2-5 and unstructured 45 seeds 1-5: the c and h read-outs on each network's 2,000 pool, then the
# path fade with the protocol of the B seeds (shadow hold, 16 steps, walking agents 4+ tiles from the target, thirsty,
# hungry and fed, 4 shards x 2,500 episodes). Seed 1 of s45 and u64 stays in trained2000_fa99519 and is pooled with
# these by the analysis; nothing there is touched.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
RUNS=$W/runs; RO=$W/neighbours_use_$V/readouts; IV=$W/interventions/neighbours_use_$V
mkdir -p "$RO" "$IV"
JOBS=$IV/submitted_jobs.txt; : > "$JOBS"
PRB=scripts/cluster/mt2_probe_tinyfat.slurm; IVS=scripts/cluster/mt2_intervene_tinyfat.slurm
sub() {   # name dependency script args...; prints the job id
  local name=$1 dep=$2; shift 2
  local d=(); [[ -n "$dep" ]] && d=(--dependency=afterok:$dep)
  local j; j=$(sbatch.tinyfat --parsable --partition=work,broadwell256,long256 "${d[@]}" --job-name=$name "$@")
  echo "$name ${j%;*}" >> "$JOBS"; echo "${j%;*}"
}
n=0
for spec in "s45 structds_tiles0045 $W/trained2000_fa99519 4100 2" "u64 unstr_tiles0064 $W/trained2000_fa99519 4200 2" \
            "u45 unstr_tiles0045 $W/u45_2000_6dae119 4300 1"; do
  read -r tag map root seed0 first <<< "$spec"
  for s in $(seq $first 5); do
    run=mt2_s64_${map}_s$s; cfg=configs/mt2/sweep64/$run.yaml; ep=$root/activations/episodes/${run}_002000/pool
    [[ -d $ep && -f $cfg && -f $RUNS/$run/model_002000.pt ]] || { echo "ERROR: pool, config or checkpoint missing for $run" >&2; exit 1; }
    ids=()
    for inp in c h; do
      ids+=($(sub ro${inp}_${tag}s$s "" $PRB linear_readout --episodes-dir $ep --config-path $cfg --run-id $run --ckp 2000 \
        --split-seed 0 --record-set sampled --input $inp --seed 0 --extra-targets home_water \
        --out-csv $RO/${run}_readout_$inp.csv --save-readout $RO/${run}_readout_$inp.npz))
      n=$((n + 1))
    done
    for k in 1 2 3 4; do
      sub pf_${tag}s${s}_$k "${ids[0]}:${ids[1]}" $IVS --experiment fade --fade-hold shadow --edit-target past_offset_8 \
        --eligibility walking --min-distance 4 --edit-state c --hold-steps 16 --follow-steps 16 --needs thirsty,hungry,fed \
        --episodes 2500 --intervene-prob 0.3 --collection-seed $((seed0 + 10 * s + k)) --run-id $run --ckp 2000 \
        --config-path $cfg --runs-dir $RUNS --debug --readout $RO/${run}_readout_c.npz --readout-h $RO/${run}_readout_h.npz \
        --out-csv $IV/${run}_002000_path_fade_shard$k.csv >/dev/null
      n=$((n + 1))
    done
  done
done
echo "submitted $n jobs: read-outs -> $RO, fades -> $IV"
