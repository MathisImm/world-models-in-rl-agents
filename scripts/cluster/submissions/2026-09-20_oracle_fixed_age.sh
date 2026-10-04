#!/bin/bash
# Can the probe integrate a path at all? The oracle, run where the answer is not confounded.
#
# path32_spawn gives the agent's whole recent path and its spawn cell, which determine the current position
# exactly. A perfect probe scores 1.00. Fitted inside an age *band* it scores 0.199, which would mean the probe -
# not the representation - bounds every position number in the programme.
#
# But that run was unfair to it. path_features writes the displacement to age-j into block j-1, so the spawn sits
# in block `age`, and age is not an input. Across a band of 8-16 the probe must infer age from the validity flags,
# gather the right block and subtract - a gather, which an MLP approximates badly. At a FIXED age the spawn is
# always in the same block and the whole computation is one fixed linear combination.
#
# So this rerun separates two very different readings of the same 0.199:
#   * oracle near 1.0 at fixed age -> the probe can integrate, the band result was the gather, and c's ~0.10
#     really does sit far below an achievable ceiling;
#   * oracle still ~0.2 at fixed age -> the probe genuinely cannot integrate, and every position number in the
#     programme is a lower bound set by the measurement rather than by the agent.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V"
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
P="--partition=work,broadwell256,long256"
OUT=$W/oracle_fixed_$V

INPUTS=c,enc_obs,none,path32,path32_spawn,c+path32_spawn,c_shuffled+path32_spawn
common="--record-set fixed --targets position --inputs $INPUTS --models mlp --queries-per-class 3 --query-dim 16 \
        --split-seed 0 --refits 3 --cap-per-split 400 --mlp-batch-size 1024 --mlp-max-steps 20000 \
        --mlp-eval-every 50 --mlp-patience 10 --mlp-lrs 1e-3 --mlp-weight-decays 0,1e-3,1e-2"

for spec in u256:mt2_s64_unstr_tiles0256_s1:5000:sweep64:sweep64 \
            m96s150:pilot_m96_struct_tiles0150_s1:2725:probe_pilots:pilot \
            sbig:pilot_m96_sbig_long_s1:3396:probe_pilots:pilot; do
  tag=${spec%%:*}; r=${spec#*:}; run=${r%%:*}; r=${r#*:}; ckp=${r%%:*}; r=${r#*:}; root=${r%%:*}; cfgdir=${r#*:}
  c6=$(printf %06d $ckp)
  ep=$W/$root/activations/episodes/${run}_${c6}/pool; cfg=configs/mt2/$cfgdir/${run}.yaml
  [[ -d $ep && -f $cfg ]] || { echo "ERROR: missing pool or config for $tag" >&2; exit 2; }
  for age in 8 16 32 64; do
    sbatch.tinyfat $P --job-name=O${age}_$tag scripts/cluster/mt2_probe_tinyfat.slurm episode_probes \
      --episodes-dir $ep --config-path $cfg --run-id $run --ckp $ckp $common --fixed-age $age \
      --out-dir $OUT/age_${age}/${run}_${c6} >/dev/null
  done
done
echo "submitted 12 jobs to $OUT"
