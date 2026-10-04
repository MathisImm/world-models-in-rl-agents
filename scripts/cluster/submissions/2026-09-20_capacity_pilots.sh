#!/bin/bash
# Is Structured Big special because it is scarce, or because it is bigger?
#
# Structured Big leads every memory measure in the programme: top of every age band, the only rung still better
# than a constant predictor at recency 33+ (0.64 against 1.0-1.24 for the 64-unit pilots), the largest interchange
# effects. It is also the only pilot with a 256-unit LSTM - verified from the checkpoint, every other pilot is 64 -
# and the only one trained with bptt_horizon 16 rather than 8. Its density is 0.43 % against 1.63 %. Three
# explanations sit in one run and the density one is the only one the programme has been crediting.
#
# Each pilot below changes exactly one thing from pilot_m96_struct_tiles0150_s1, so the three come apart:
#
#   bptt16      credit assignment alone  - bptt 8 -> 16
#   tiles0040   scarcity alone           - 150 tiles -> 40, Structured Big's density
#   h512bptt32  capacity pushed past it  - hidden 64 -> 512 and bptt 8 -> 32 together
#
# The third deliberately moves two things at once. It is not part of the decomposition; it asks whether the
# memory advantage keeps rising with capacity or saturates, which decides whether width is a knob worth a ladder
# or a one-off confound to control for. Read it against the h256 arm already training on the map-64 sweep.
#
# TinyGPU, not Alex: none of this is GPU-bound. The 64-unit runs go on rtx3080; the 512-unit one goes on v100 for
# the memory headroom, since batch_rows 128 x bptt 32 holds 4,096 timesteps of a 512-wide state in the graph.
# The launcher keeps the cluster, partition and GPU type of the job that submits it, so resubmissions after the
# 24 h limit stay where they started.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"

export MT2_SBATCH="sbatch.tinygpu --partition=rtx3080 --gres=gpu:rtx3080:1"
bash scripts/cluster/mt2_submit.sh 3 \
  configs/mt2/pilot/pilot_m96_struct_bptt16_s1.yaml \
  configs/mt2/pilot/pilot_m96_struct_tiles0040_s1.yaml

export MT2_SBATCH="sbatch.tinygpu --partition=v100 --gres=gpu:v100:1"
bash scripts/cluster/mt2_submit.sh 3 \
  configs/mt2/pilot/pilot_m96_struct_h512bptt32_s1.yaml
