#!/bin/bash
# Arrival at the main water's lake against its cell (lake_arrival.py; 15 October; Fig. 4 arrival rule): the pre-return
# events of Fig. 4b and 4d, thirst 12 and 4 steps before the turn, five seeds of each map at 2,000, with their maps
# regenerated from the collection seeds. One analysis job per run (Woody, 4 CPUs). Files and collection seeds:
#   structured 64      prereturn_consumption_2b49264 (lead 12: 3000 + 100 s + 31, lead 4: 7000 + 10 s + 1);
#   s45 / u64 seed 1   trained2000_fa99519 (lead 12: 4150 / 4250), prereturn_neighbours_56669d5 (lead 4: 4301 / 4401);
#   s45 / u64 s 2-5    prereturn_core_c302344 (seed0 + 10 s + 1 for lead 12, + 2 for lead 4; seed0 7100 / 7200);
#   unstructured 45    prereturn_u45_1075982 (8500 + 10 s + 1 for lead 12, + 2 for lead 4).
# A wrong seed stops the job (main-water cells not water on the regenerated map). Run on the Woody frontend.
set -euo pipefail
cd "${MT2_REPO:?set MT2_REPO to the cluster checkout}"
git pull -q --ff-only
V=$(git rev-parse --short HEAD); echo "commit $V" >&2
W="${MT2_WORK:?set MT2_WORK to the mt2 work directory}"
I=$W/interventions; OUT=$W/lake_arrival_$V; mkdir -p $OUT/maps
JOBS=$OUT/submitted_jobs.txt; : > $JOBS
for map in structds_tiles0064 structds_tiles0045 unstr_tiles0064 unstr_tiles0045; do
  for s in 1 2 3 4 5; do
    run=mt2_s64_${map}_s$s; f=${run}_002000_water_thirst_lead
    case $map in
      structds_tiles0064) a=$I/prereturn_consumption_2b49264/${f}12.csv:$((3000 + 100 * s + 31))
                          b=$I/prereturn_consumption_2b49264/${f}4.csv:$((7000 + 10 * s + 1)) ;;
      unstr_tiles0045)    a=$I/prereturn_u45_1075982/${f}12.csv:$((8500 + 10 * s + 1))
                          b=$I/prereturn_u45_1075982/${f}4.csv:$((8500 + 10 * s + 2)) ;;
      *) if [[ $map == structds_tiles0045 ]]; then s1=4150; n1=4301; s0=7100; else s1=4250; n1=4401; s0=7200; fi
         if (( s == 1 )); then a=$I/trained2000_fa99519/${f}12.csv:$s1; b=$I/prereturn_neighbours_56669d5/${f}4.csv:$n1
         else a=$I/prereturn_core_c302344/${f}12.csv:$((s0 + 10 * s + 1)); b=$I/prereturn_core_c302344/${f}4.csv:$((s0 + 10 * s + 2)); fi ;;
    esac
    for x in $a $b; do [[ -f ${x%:*} ]] || { echo "ERROR: missing ${x%:*}" >&2; exit 1; }; done
    j=$(sbatch --parsable --cpus-per-task=4 --time=04:00:00 --job-name=lake_$run scripts/cluster/mt2_analysis_tinyfat.slurm \
        lake_arrival.py --config-path configs/mt2/sweep64/$run.yaml --run-id $run --maps-dir $OUT/maps \
        --out-csv $OUT/${run}_lake_arrival.csv --file $a --file $b); j=${j%;*}
    echo "lake_$run $j woody" >> $JOBS
  done
done
echo "submitted $(wc -l < $JOBS) jobs on Woody: $OUT" >&2
