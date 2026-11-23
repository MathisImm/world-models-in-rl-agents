# Submissions as run

Scripts that submitted the TinyFat analysis and intervention jobs recorded in the planning handoff, kept so every job's
arguments can be traced. Run from a frontend with `MT2_REPO` (the cluster checkout) and `MT2_WORK` (the mt2 work
directory) set; each pulls the checkout first and prints the commit it submits from. Job ids are in the handoff rows of
the same date.

- `2026-09-17_home.sh` - home-water steering battery and crossed-need place control (11 pilots), swap8 with drinking sites
- `2026-09-17_foliage.sh` - foliage-state steering, eaten-foliage behaviour and probe (11 pilots)
- `2026-09-17_exc.sh` - excursion trips and choices (11 pilots)
- `2026-09-17_fd.sh` - fictive displacement (position edits on trips); this is the resubmission after the maps-dir fix, which cancelled the first four rollout jobs and reused the read-outs 1524143 / 1524146 fitted by the first version
- `2026-09-17_oasis.sh` - rotated oasis memory at departure, after home-water read-outs
- `2026-09-17_smoke.sh` - smoke tests of cross-need swaps, observation patch, interchange and replay
- `2026-09-17_targeted.sh` - observation patch, swaps within and across needs, subspace interchange, all with replay (obs_patch and interchange failed at start; see the resubmission)
- `2026-09-17_targeted_resubmit.sh` - obs_patch after the dead-agent fix, interchange with the dependency flag in the right place
- `2026-09-17_held_edits_rerun.sh` - held position (fictive displacement) and held oasis edits after the held-target fix, with replay
- `2026-09-17_scheme2_smoke.sh` - smoke tests of the prev_h_and_c edit scheme (held position edit, water interchange)
- `2026-09-17_dynamics.sh` - linearised dynamics on six pilots on Woody, after c and h read-outs
- `2026-10-05_ready_leaves.sh` - the ready leaves of the results tree: shadow fades, position edit, pre-return and water patches on B; neighbour path fade and thirst pre-return; returns on B; width battery and retention on the 256-unit twins; BPTT 8 vs 16 at matched update 2,700
- `2026-10-05_peak_seeds_body.sh` - body ladder and gate attribution on B; path fade and thirst pre-return on B at update 400; pools and read-outs of B seeds 1-5 at 2,000; Act 1 battery on seeds 4 and 5
- `2026-10-05_body_ladder_c.sh` - the body ladder written to c on the m64 pilot (development; prediction in the ledger at body.html#c-ladder)
- `2026-10-05_probe_round_small_nodes.sh` - the sweep probe round moved to Woody's 4-core nodes; the two neighbours recollected to the collection standard (2,400 episodes, 32 frames, ages 8-256 with 24 and 31)
- `2026-10-05_retention_matched_levels.sh` - retention at matched body levels (food 36/69, water 36/96) on the three pools whose percentiles differed
- `2026-10-05_body_B_rerun.sh` - the body ladder on B after the marginal-arm skip fix
- `2026-10-05_width_matched.sh` - width-matched contrast (256-unit twins projected to 64 dimensions) and the 64-unit retention partner of unstructured 256
- `2026-10-05_h512_pilot.sh` - the 512-unit, BPTT-32 pilot against the 64-unit BPTT-16 pilot (appendix width line)
- `2026-10-05_retention_seeds.sh` - retention on B seeds 1-5 at update 2,000 (spread of the body effect between policies)
- `2026-10-05_retrace_null_B.sh` - random-walk and shortest-path references for the returns on B
- `2026-10-05_B_update200.sh` - B at update 200 (memory peak): collection, read-outs, path fade and thirst pre-return
- `2026-10-05_trained_2000.sh` - the trained agents at update 2,000: B seeds 1-5 (Act 1 battery, Acts 2-3 core), neighbours seeds 1-5 and Original Hard seeds 1-2 (Act 1; core experiments on seed 1)
- `2026-10-05_plateau_check.sh` - structured 16 at 2,000 against 5,000 (gate for the Layer 2 framing)
- `2026-10-06_reruns.sh` - the night's failures: water fade B seed 2 shards 3/6/7 (relative shadow guard), BPTT-8 position battery
- `2026-10-06_water_fade_B200.sh` - water fade on B at update 200 (Woody)
- `2026-10-06_water_fade_B400.sh` - water fade on B at update 400 (Woody)
- `2026-10-06_verify_analyses.sh` - the analyses first run inline on 5-6 October, re-run as committed scripts on a compute node
- `2026-10-06_prereturn_neighbours.sh` - the seven remaining pre-return variants on both neighbours at 2,000 (Woody)
- `2026-11-17_fill_500_750.sh` - updates 500 and 750 for the path fade (Fig. 3d) and retention (Fig. 4e) over training, four maps, seeds 1-3, protocols of 2026-10-12 (TinyFat); intervene.py since then only logs more columns
- `2026-11-17_path_integration_source.sh` - what the state integrates its displacement from: favoured or real move, with and without a changing view (B seeds 1-5 at 2,000)
