#!/bin/bash
# Does an installed value survive because the recurrence keeps it, or because the agent acts on it?
# Each pilot runs the same position edit twice: free running and with --freeze-actions, which drives the episode
# with the actions of its natural run so the edited agent sees exactly the observations it would have seen. Both
# need --replay, which also writes the natural read-out trace the decay is measured against.
# Also resubmits the two sham-hold jobs of 2026-09-18_controls.sh, which were started before the held placebo was
# fixed (it repeated its random step at every held step and so paid 3.2x the treated arm's dose).
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo $V
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
I=$W/interventions
O=$I/selffulfil_$V
mkdir -p $O
P="--partition=work,broadwell256,long256"
scancel -M tinyfat 1524657 1524661            # the sham jobs with the stacking placebo
for spec in pilot_m64_struct_tiles0063_s1:3235 pilot_m96_struct_tiles0150_s1:2725; do
  run=${spec%%:*}; ckp=${spec##*:}; c6=$(printf %06d $ckp)
  tag=$(echo $run | sed 's/pilot_//; s/_s1//')
  common="--run-id $run --ckp $ckp --config-path configs/mt2/pilot/$run.yaml --runs-dir $W/runs --debug"
  edit="--experiment edit --edit-target position --eligibility home_trip --shift-cells 6 --min-distance 4 \
        --needs thirsty,sated --edit-state c --readout $I/${run}_${c6}_readout_fd.npz"
  for mode in free frozen; do
    extra=$([ $mode = frozen ] && echo "--freeze-actions" || echo "")
    sbatch.tinyfat $P --job-name=sf_${mode}_$tag scripts/cluster/mt2_intervene_tinyfat.slurm $edit \
      --hold-steps 0 --follow-steps 16 --episodes 1200 --collection-seed 721 --intervene-prob 0.05 \
      --replay $extra $common --out-csv $O/${run}_selffulfil_${mode}.csv
  done
  sbatch.tinyfat $P --job-name=ctl_fdsham_$tag scripts/cluster/mt2_intervene_tinyfat.slurm $edit \
    --hold-steps 8 --sham-hold --follow-steps 24 --episodes 2500 --collection-seed 713 --intervene-prob 0.05 \
    $common --out-csv $I/controls_$V/${run}_fd_hold8_sham.csv
done
