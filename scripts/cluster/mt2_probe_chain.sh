#!/usr/bin/env bash
# Collect -> probe -> verify -> queue the collection for deletion: one Slurm dependency chain per checkpoint on TinyFat.
#
#   bash scripts/cluster/mt2_probe_chain.sh <run_id> <config> <runs_dir> <out_root> <episodes> <partition> <cpus> <ckp> [<ckp> ...]
#
# <cpus> is passed as --cpus-per-task to every job, so partitions with smaller nodes (broadwell256: 24 cores) can be used.
#
# Collection and position probe use the stage-A settings. verify_outputs appends each verified collection to
# <out_root>/deletion_queue.csv; nothing is deleted (plan D7, Mathis deletes). Refuses to start when a collection or
# probe directory already exists. Run from the repository checkout on the TinyFat frontend.
set -euo pipefail
RUN=${1:?run id}; CFG=${2:?config}; RUNS=${3:?training runs directory}; ROOT=${4:?out root}
EPISODES=${5:?episodes per collection}; PART=${6:?partition}; CPUS=${7:?cpus per task}
shift 7
(( $# > 0 )) || { echo "ERROR: no checkpoints given" >&2; exit 1; }
[[ -f scripts/cluster/mt2_collect_tinyfat.slurm ]] || { echo "ERROR: run from the repository root" >&2; exit 1; }
[[ -f "$CFG" ]] || { echo "ERROR: $CFG missing" >&2; exit 1; }
INPUTS=c,h,obs,enc_obs,tile_obs,enc_tiles,obs_hist8,none
MLP=(--mlp-batch-size 1024 --mlp-max-steps 20000 --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3
     --mlp-weight-decays 0,1e-3,1e-2)
jobid() { grep -o "[0-9]\+" | head -1; }
for CKP in "$@"; do
  C=$(printf %06d "$CKP"); EP=$ROOT/activations/episodes/${RUN}_$C; OUT=$ROOT/probes/${RUN}_$C
  [[ -f $RUNS/$RUN/model_$C.pt ]] || { echo "ERROR: $RUNS/$RUN/model_$C.pt missing" >&2; exit 1; }
  if [[ -e $EP || -e $OUT ]]; then echo "ERROR: $EP or $OUT already exists" >&2; exit 1; fi
  col=$(sbatch.tinyfat --partition="$PART" --cpus-per-task="$CPUS" --job-name="chcol_${RUN}_$C" scripts/cluster/mt2_collect_tinyfat.slurm \
        "$RUN" "$CKP" "$RUNS" "$CFG" "$ROOT" "$EPISODES" 8 8,16,32,64,128,256 7 config 8 | jobid)
  [[ -n "$col" ]] || { echo "ERROR: collection submission failed for $RUN @ $CKP" >&2; exit 1; }
  pro=$(sbatch.tinyfat --partition="$PART" --cpus-per-task="$CPUS" --dependency=afterok:"$col" --job-name="chpos_${RUN}_$C" \
        scripts/cluster/mt2_probe_tinyfat.slurm episode_probes --episodes-dir "$EP/pool" --config-path "$CFG" \
        --run-id "$RUN" --ckp "$CKP" --record-set sampled --targets position --inputs "$INPUTS" --models ridge_coord,mlp \
        --split-seed 0 --refits 1 --queries-per-class 3 --query-dim 16 "${MLP[@]}" --out-dir "$OUT" | jobid)
  ver=$(sbatch.tinyfat --partition="$PART" --cpus-per-task="$CPUS" --dependency=afterok:"$pro" --job-name="chver_${RUN}_$C" \
        scripts/cluster/mt2_probe_tinyfat.slurm verify_outputs --episodes-dir "$EP/pool" --probe-dir "$OUT" \
        --targets position --inputs "$INPUTS" --queue "$ROOT/deletion_queue.csv" | jobid)
  echo "$RUN @ $CKP: collect $col -> probe $pro -> verify $ver"
done
