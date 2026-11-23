#!/bin/bash -l
#SBATCH --job-name=on_trip_identity
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=<CLUSTER_HOME>/logs/mt2/intervene_%x_%j.log
#SBATCH --export=NONE
#
# Check 1 of --eligibility on_trip (22 Nov 2026): the rule leaves every other rule's collection unchanged. The same
# short collections under --eligibility walking (the path fade) and home_trip (the main-water fade as collected so far)
# are run with the code before the rule (OLD_SRC, a worktree at 1e1d245) and with it (NEW_SRC), and the event tables
# must be byte-identical. The new code also runs each twice, so a difference is not mistaken for nondeterminism.
#
#   sbatch.tinyfat scripts/cluster/mt2_on_trip_identity.slurm OLD_SRC NEW_SRC OUT RUN CFG READOUT_DIR RUNS_DIR EPISODES
set -euo pipefail
unset SLURM_EXPORT_ENV
[[ $# -eq 8 ]] || { echo "ERROR: OLD_SRC NEW_SRC OUT RUN CFG READOUT_DIR RUNS_DIR EPISODES" >&2; exit 2; }
OLD=$1 NEW=$2 OUT=$3 RUN=$4 CFG=$5 RO=$6 RUNS=$7 EPISODES=$8
source <WORK>/venvs/mt2/bin/activate
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
[[ -n "${TMPDIR:-}" && -d "$TMPDIR" ]] || { echo "ERROR: no job TMPDIR" >&2; exit 2; }
mkdir -p "$OUT"
cd <CLUSTER_HOME>/rl-mt-repro-mt2   # configs and relative paths; the code comes from PYTHONPATH
echo "host=$(hostname) start=$(date -Iseconds)"
common=(--experiment fade --fade-hold shadow --edit-state c --hold-steps 16 --follow-steps 16 --min-distance 4
        --run-id "$RUN" --ckp 2000 --config-path "$CFG" --runs-dir "$RUNS" --debug
        --readout "$RO/${RUN}_readout_c.npz" --readout-h "$RO/${RUN}_readout_h.npz" --episodes "$EPISODES" --device cpu)
walking=(--edit-target past_offset_8 --eligibility walking --needs thirsty,hungry,fed --intervene-prob 0.3
         --collection-seed 7011)
home=(--edit-target home_offset --eligibility home_trip --max-distance 8 --require-approach --needs thirsty,hungry,fed
      --intervene-prob 0.9 --collection-seed 3161)
for version in old new new_repeat; do
    src=$NEW; [[ $version == old ]] && src=$OLD
    where=$(PYTHONPATH=$src/src python -c "import rlmt_repro; print(rlmt_repro.__file__)")
    echo "$version: rlmt_repro from $where"
    [[ $where == $src/src/* ]] || { echo "ERROR: $version imports rlmt_repro from $where, not $src/src" >&2; exit 1; }
    PYTHONPATH=$src/src python -m rlmt_repro.collection.intervene "${common[@]}" "${walking[@]}" \
        --maps-dir "$TMPDIR/maps_$version" --out-csv "$OUT/${version}_walking.csv"
    PYTHONPATH=$src/src python -m rlmt_repro.collection.intervene "${common[@]}" "${home[@]}" \
        --maps-dir "$TMPDIR/maps_$version" --out-csv "$OUT/${version}_home.csv"
done
status=0
for rule in walking home; do
    rows=$(($(wc -l < "$OUT/new_$rule.csv") - 1))
    if cmp -s "$OUT/new_$rule.csv" "$OUT/new_repeat_$rule.csv"; then echo "$rule: new twice identical ($rows events)"
    else echo "$rule: NEW IS NOT DETERMINISTIC"; status=1; fi
    if cmp -s "$OUT/old_$rule.csv" "$OUT/new_$rule.csv"; then echo "$rule: old and new identical ($rows events)"
    else echo "$rule: OLD AND NEW DIFFER"; status=1; fi
done
echo "end=$(date -Iseconds)"
exit $status
