#!/bin/bash -l
#
# Train one mt2 run on a GPU for up to 24 h; resubmit until train.stop_update is reached.
#
# Usage (in the repository checkout):
#   Alex:    bash scripts/cluster/mt2_submit.sh <max_jobs> configs/mt2/<set>/<run>.yaml [...]
#   TinyGPU: MT2_SBATCH="sbatch.tinygpu --partition=a100 --gres=gpu:a100:1" \
#              bash scripts/cluster/mt2_submit.sh <max_jobs> configs/mt2/<set>/<run>.yaml [...]
#   max_jobs: 24 h jobs allowed per run (pilots: 1)
# The #SBATCH lines below are the Alex defaults; options given at submission override them, and a resubmission
# keeps the cluster, partition and GPU type of the job that submits it.
#
# Near the time limit the training process gets SIGTERM, saves a checkpoint at the current update and exits 0.
# The job resubmits itself in that case while the final checkpoint is missing. A stall (no completed update for 30 min;
# the environment workers of pufferlib's multiprocessing pool occasionally stop answering - 9 of the first 20
# sweep64 jobs) is resubmitted as well, at most MAX_STALLS times per job slot: the trainer resumes from its latest
# checkpoint (every 25 updates), exactly as after the time limit, so a stall costs at most 25 recomputed updates. A
# crash, a stall without any checkpoint, too many stalls or an exhausted job budget ends the chain.
# A trainer that saves at the time limit but then hangs on shutdown (killed after 900 s, exit 137) is resubmitted only when the checkpoint at the update in
# progress.txt and trainer_state.pt (written atomically, after the model) were both written after the SIGTERM and
# the state loads and names that checkpoint.
#
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --time=24:00:00
#SBATCH --export=NONE
#SBATCH --output=../logs/mt2/%x_%j.log
#SBATCH --error=../logs/mt2/%x_%j.log
# Logs: ../logs/mt2, relative to the submit directory (the checkout); create it before submitting.

set -euo pipefail
unset SLURM_EXPORT_ENV
export http_proxy=http://proxy:80 https_proxy=http://proxy:80

CONFIG=${1:?config path}
MAX_JOBS=${2:?number of 24 h jobs allowed for this run}
JOB_INDEX=${3:?index of this job in the chain}
STALLS=${4:-0}                         # stalls already resubmitted in this job slot
MAX_STALLS=3

REPO="${MT2_REPO:?set MT2_REPO to the repository checkout (in the cluster login profile: jobs run with --export=NONE)}"
VENV="${MT2_VENV:?set MT2_VENV to the mt2 venv (in the cluster login profile: jobs run with --export=NONE)}"
DATA_DIR="${MT2_WORK:?set MT2_WORK to the mt2 work directory (in the cluster login profile: jobs run with --export=NONE)}/runs"
WANDB_KEY="${MT2_WANDB_KEY:?set MT2_WANDB_KEY to the file holding the W&B API key (in the cluster login profile: jobs run with --export=NONE)}"
MAX_RUNTIME=$((23 * 3600 + 30 * 60))   # stop 30 min before the limit so the checkpoint can be written

source "$VENV/bin/activate"
cd "$REPO"
[[ -f "$CONFIG" ]] || { echo "ERROR: config $CONFIG missing"; exit 2; }
[[ -f "$WANDB_KEY" ]] || { echo "ERROR: W&B key $WANDB_KEY missing"; exit 2; }
[[ -n "${WANDB_ENTITY:-}" ]] || { echo "ERROR: set WANDB_ENTITY in the cluster login profile (jobs run with --export=NONE; the configs carry no W&B entity)"; exit 2; }
RUN=$(basename "$CONFIG" .yaml)
STOP=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['basic']['train']['stop_update'])" "$CONFIG")
FINAL="$DATA_DIR/$RUN/model_$(printf %06d "$STOP").pt"
mkdir -p "$DATA_DIR"

echo "run=$RUN job=$JOB_INDEX/$MAX_JOBS stalls=$STALLS host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) commit=$(git rev-parse --short HEAD) start=$(date -Iseconds)"
if [[ -f "$FINAL" ]]; then
  echo "already finished: $FINAL"
  exit 0
fi

# One job per run across clusters (shared file system): the lock is refreshed every minute while training and
# released when this script exits.
LOCK="$DATA_DIR/$RUN.lock"
if [[ -f "$LOCK" && "$(cat "$LOCK")" != "released" ]] && (( $(date +%s) - $(stat -c %Y "$LOCK") < 600 )); then
  echo "ERROR: $LOCK held by $(cat "$LOCK"), refreshed $(( $(date +%s) - $(stat -c %Y "$LOCK") )) s ago; not starting a second job"
  exit 6
fi
echo "$SLURM_CLUSTER_NAME:$SLURM_JOB_ID" > "$LOCK"
trap 'echo released > "$LOCK"' EXIT

START=$(date +%s)
# Own session and process group, so a crashed run whose environment workers keep it alive can be killed as a whole.
setsid rlmt-train -a basic --config-path "$CONFIG" --train.data-dir "$DATA_DIR" --wandb-key "$WANDB_KEY" \
  -n "$RUN" --env.maps-path "$TMPDIR/maps/" &
PID=$!

resubmit() {  # $1: job index, $2: stalls in that job slot; same cluster, partition and GPU type as this job
  local gres
  gres=$(scontrol show job "$SLURM_JOB_ID" | grep -o 'TresPerNode=[^ ]*' | sed 's|TresPerNode=gres/||; s|TresPerNode=||')
  [[ -n "$gres" ]] || { echo "ERROR: cannot read the GPU request of job $SLURM_JOB_ID for the resubmission"; exit 5; }
  echo "resubmitting as job $1 of $MAX_JOBS (stalls in this slot: $2)"
  sbatch --clusters="$SLURM_CLUSTER_NAME" --partition="$SLURM_JOB_PARTITION" --gres="$gres" \
    --job-name "$SLURM_JOB_NAME" "$REPO/scripts/cluster/mt2_train.slurm" "$CONFIG" "$MAX_JOBS" "$1" "$2"
}

stop_run() {  # $1: "main" (SIGTERM to the trainer only, it saves a checkpoint) or "group"; SIGKILL the group after $2 s
  if [[ "$1" == main ]]; then kill -TERM "$PID" 2>/dev/null || true; else kill -TERM -- "-$PID" 2>/dev/null || true; fi
  for _ in $(seq 1 $(( $2 / 10 ))); do kill -0 "$PID" 2>/dev/null || return 0; sleep 10; done
  echo "ERROR: training still running $2 s after SIGTERM; SIGKILL to its process group"
  kill -KILL -- "-$PID" 2>/dev/null || true
}

# Stall guard: the trainer rewrites PROGRESS after every update (15-40 s each). GPU utilisation is no stall signal:
# the small recurrent policies leave the GPU below 5 % for long stretches of normal training.
PROGRESS="$DATA_DIR/$RUN/progress.txt"
STALL_LIMIT=1800
stopped_for_time=0
while kill -0 "$PID" 2>/dev/null; do
  sleep 60
  touch "$LOCK"
  now=$(date +%s)
  elapsed=$(( now - START ))
  if (( elapsed >= MAX_RUNTIME )); then
    echo "time limit near after $((elapsed / 60)) min: SIGTERM"
    stopped_for_time=1
    term_at=$(date +%s)
    stop_run main 900
    break
  fi
  last=$START
  if [[ -f "$PROGRESS" ]] && (( $(stat -c %Y "$PROGRESS") > last )); then last=$(stat -c %Y "$PROGRESS"); fi
  if (( now - last >= STALL_LIMIT )); then
    echo "ERROR: no completed update for $(( (now - last) / 60 )) min ($(cat "$PROGRESS" 2>/dev/null || echo 'no progress file')); Python stacks of the stuck processes follow, then the run stops"
    kill -USR1 -- "-$PID" 2>/dev/null || true
    sleep 30
    stop_run group 120
    wait "$PID" 2>/dev/null || true
    if (( STALLS >= MAX_STALLS )); then
      echo "ERROR: $STALLS stalls already resubmitted in job slot $JOB_INDEX; not resubmitting"
      exit 3
    fi
    if ! compgen -G "$DATA_DIR/$RUN/model_*.pt" > /dev/null; then
      echo "ERROR: stalled before the first checkpoint; not resubmitting"
      exit 3
    fi
    resubmit "$JOB_INDEX" $((STALLS + 1))
    exit 3
  fi
done

set +e
wait "$PID"
rc=$?
set -e
echo "training exit code $rc after $(( ($(date +%s) - START) / 60 )) min"

if [[ -f "$FINAL" ]]; then
  echo "finished: $FINAL"
  exit 0
fi
if (( stopped_for_time == 1 && rc == 0 )); then
  if (( JOB_INDEX < MAX_JOBS )); then
    resubmit $((JOB_INDEX + 1)) 0
  else
    echo "stopped at the job budget ($JOB_INDEX of $MAX_JOBS jobs) before update $STOP"
  fi
  exit 0
fi
if (( stopped_for_time == 1 )); then
  upd=$(awk '{print $2}' "$PROGRESS")
  ckpt="$DATA_DIR/$RUN/model_$(printf %06d "$upd").pt"
  state="$DATA_DIR/$RUN/trainer_state.pt"
  if [[ -f "$ckpt" && -f "$state" ]] && (( $(stat -c %Y "$ckpt") >= term_at && $(stat -c %Y "$state") >= term_at )) \
     && python -c "import os, sys, torch; s = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
assert s['model_name'] == os.path.basename(sys.argv[2]), (s['model_name'], sys.argv[2])" "$state" "$ckpt"; then
    echo "WARNING: the trainer saved update $upd after the time-limit SIGTERM but did not exit (exit $rc);" \
         "$ckpt and $state were written after the SIGTERM and the state names it, so the chain continues"
    if (( JOB_INDEX < MAX_JOBS )); then
      resubmit $((JOB_INDEX + 1)) 0
    else
      echo "stopped at the job budget ($JOB_INDEX of $MAX_JOBS jobs) before update $STOP"
    fi
    exit 0
  fi
  echo "ERROR: no checkpoint at update $upd written after the time-limit SIGTERM (or its trainer state does not load or names another checkpoint)"
fi
echo "ERROR: training ended (exit $rc) without reaching update $STOP; not resubmitting"
exit 4
