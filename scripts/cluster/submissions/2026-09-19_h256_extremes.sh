#!/bin/bash
# The width twins at the regrowth extremes, on TinyGPU because Alex is saturated (52 jobs queued, 24 running).
#
# What they are for. The Introduction wants to say the environment matters more than the architecture, and the plan
# records that this needs a direct comparison on one scale: the environment-sweep effect against an architecture
# effect, with seed replicates. The published width and depth effects lie inside run-to-run variation, so the claim
# currently has no evidence behind it and is phrased as the hypothesis the design tests.
#
# These are the environment extremes crossed with hidden 256 against the sweep's default, so the architecture
# contrast is measured in the same units as the environment contrast, on the same maps, with the same protocol.
# Both ladders, because the environment effect we actually have evidence for is on the density ladder and the
# architecture comparison has to be made against that one, not only against regrowth:
#   * regrowth extremes: regrow0125 and regrow2000 (h256 configs already existed);
#   * density extremes:  tiles 16 (0.39 %) and tiles 256 (6.25 %), a 16x density span that brackets everything the
#     flat band and the age-matched control put in doubt.
# Both generators, so the architecture effect can be read against the environment effect within each one rather
# than pooled across them - the age-matched control already showed the two generators disagreeing. The structured
# tile ladder stops at 64 tiles, so its density span is only 4x against the unstructured 16x; if the environment
# effect there is small, the comparison on that pair is weak by construction and the regrowth pair carries it.
# Seed 1 first; the remaining seeds follow once these land, since the point is a comparison of effect sizes and one
# seed cannot give either of them an interval.
#
# TinyGPU note: the launcher keeps the cluster, partition and GPU type of the job that submits it, so a resubmission
# after the 24 h limit or a stall stays on TinyGPU rather than migrating to Alex.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V

export MT2_SBATCH="sbatch.tinygpu --partition=a100 --gres=gpu:a100:1"
bash scripts/cluster/mt2_submit.sh 3 \
  configs/mt2/sweep64/mt2_s64_structds_tiles0016_h256_s1.yaml \
  configs/mt2/sweep64/mt2_s64_structds_tiles0064_h256_s1.yaml \
  configs/mt2/sweep64/mt2_s64_structds_regrow0125_h256_s1.yaml \
  configs/mt2/sweep64/mt2_s64_structds_regrow2000_h256_s1.yaml
