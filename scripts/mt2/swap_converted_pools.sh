#!/bin/bash
# Replace pools by their verified int16 copies (convert_pool_int16.py). For each episodes directory given:
#   * <dir>/pool_int16/VERIFIED must exist, and pool_int16 must hold as many episode files as pool;
#   * no queued or running job of this user may name the directory (it could be reading the pool);
# only then is <dir>/pool removed and <dir>/pool_int16 renamed to pool. Anything else is reported and skipped.
#
#   bash scripts/mt2/swap_converted_pools.sh [--dry-run] <episodes dir> [...]
set -uo pipefail
DRY=0; [[ "${1:-}" == "--dry-run" ]] && { DRY=1; shift; }
(( $# > 0 )) || { echo "usage: swap_converted_pools.sh [--dry-run] <episodes dir> [...]" >&2; exit 2; }
jobs_text=$(squeue -u "$USER" -h -o "%i" | while read -r j; do scontrol show job "$j" 2>/dev/null; done)
done=0; skipped=0
for dir in "$@"; do
  dir=${dir%/}
  if [[ ! -f "$dir/pool_int16/VERIFIED" ]]; then echo "SKIP $dir: no verified copy"; skipped=$((skipped+1)); continue; fi
  n_old=$(find "$dir/pool" -maxdepth 1 -name 'episode_*.pt' | wc -l)
  n_new=$(find "$dir/pool_int16" -maxdepth 1 -name 'episode_*.pt' | wc -l)
  if [[ "$n_old" -eq 0 || "$n_old" -ne "$n_new" ]]; then echo "SKIP $dir: $n_old original files, $n_new converted"; skipped=$((skipped+1)); continue; fi
  if grep -qF "$dir" <<< "$jobs_text"; then echo "SKIP $dir: a queued or running job refers to it"; skipped=$((skipped+1)); continue; fi
  if (( DRY )); then echo "WOULD SWAP $dir ($n_old files)"; continue; fi
  rm -r -- "$dir/pool" && mv -- "$dir/pool_int16" "$dir/pool" && echo "SWAPPED $dir" && done=$((done+1))
done
echo "swapped $done, skipped $skipped"
