#!/bin/bash
# The jobs still pending on TinyFat on 13 October (afternoon), moved to Woody, which had 35 idle nodes again:
#   the path fade over training on structured 64 and 45 (108 jobs; use_training_maps_cf25f6a), about an hour each;
#   the u45 pre-return jobs not yet started (prereturn_u45_1075982), with deferred continuations: pre-return jobs of
#   8,000 episodes can pass Woody's 24 h limit (prereturn_consumption_2b49264 did).
# The running u45 pre-return jobs stay on TinyFat. Run the tinyfat part on the TinyFat frontend, then the woody part on
# the Woody frontend, after a pull on each.
set -euo pipefail
PART=${1:?usage: $0 tinyfat|woody}
M=scripts/cluster/move_pending_to_woody.sh
if [[ $PART == tinyfat ]]; then
  bash $M tinyfat interventions/use_training_maps_cf25f6a '^pt_(B|s45)s' structured
  bash $M tinyfat interventions/prereturn_u45_1075982 '^pr_u45s' pending
else
  bash $M woody interventions/use_training_maps_cf25f6a '^pt_(B|s45)s' structured
  bash $M woody interventions/prereturn_u45_1075982 '^pr_u45s' pending --continue
fi
