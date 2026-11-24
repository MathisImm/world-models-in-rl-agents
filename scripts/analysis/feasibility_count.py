"""How often does each act's core experiment find a usable situation on a map? Counts only, never outcomes.

    feasibility_count.py --episodes-dir <pool> --run <run name> --out-csv <file> [--max-episodes 600]

Choosing the confirmation maps must not spend them, so this reads only what the agents did - trajectories, vitals and
the map - and counts, per 1,000 episodes, the situations each intervention would act on. A situation counts again for
the same agent only after a 16-step follow window, as an intervention would.

  * thirsty_water_4_8   - thirsty (water <= 40, food >= 70), a remembered water cell 4-8 moves away (Manhattan), no
                          water in view: the thirsty fade;
  * not_thirsty_water   - fed or hungry with a remembered water cell at least 3 moves away, none in view: the water
                          observation patch;
  * fed_foliage         - fed with a remembered foliage cell at least 3 away, none in view: the foliage dwell;
  * walking             - at least 4 moves from where it stood 8 steps ago: the path fade;
  * returns             - trips that leave the home water's view for at least 4 steps and come back into it: the
                          pre-return patches (home = the water drunk from in the most bouts over the life);
  * lives_age_32/64/128 - lives reaching those ages: the fixed-age probes and the replay.
  * steps, steps_water_in_view - all steps of all lives and those with a water tile in view (how often memory is
                          not needed to find water); median_life_steps - the median life (written as n, no rate).
"""
import argparse
import csv

import numpy as np

from rlmt_repro.drink_sites import DrinkMemory
from rlmt_repro.probing.episode_data import load_records

WATER, FOLIAGE, VIEW, FOLLOW = 1, 4, 1, 16
LOW, HIGH = 40, 70


def need(food, water):
    if water <= LOW and food >= HIGH:
        return "thirsty"
    if food <= LOW and water >= HIGH:
        return "hungry"
    if food >= HIGH and water >= HIGH:
        return "fed"
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--run", required=True, help="run name written to the CSV (e.g. mt2_s64_structds_tiles0064_s1)")
    ap.add_argument("--out-csv", required=True, help="one row per count: run, episodes, count, n, per_1000_episodes")
    ap.add_argument("--max-episodes", type=int, default=600)
    args = ap.parse_args(argv)
    records = load_records(args.episodes_dir, "sampled", 0)
    if records.vitals is None:
        raise SystemExit(f"{args.episodes_dir}: no vitals")
    counts = {k: 0 for k in ("thirsty_water_4_8", "not_thirsty_water", "fed_foliage", "walking", "returns",
                             "lives", "lives_age_32", "lives_age_64", "lives_age_128", "steps", "steps_water_in_view")}
    life_lengths = []
    episodes = sorted({e for e, _ in records.trajectories if e < args.max_episodes})
    for (e, aid), traj in records.trajectories.items():
        if e >= args.max_episodes:
            continue
        traj = traj.astype(np.int64)
        vit = records.vitals[(e, aid)].astype(np.int64)
        tiles = records.tiles[e]
        water, foliage = np.argwhere(tiles == WATER), np.argwhere(tiles == FOLIAGE)
        water_set = {(int(r), int(c)) for r, c in water}
        life = len(traj) - 1
        counts["lives"] += 1
        life_lengths.append(life)
        for age in (32, 64, 128):
            counts[f"lives_age_{age}"] += life >= age
        seen_w = np.full(len(water), -1); seen_f = np.full(len(foliage), -1)
        last = {k: -10 ** 9 for k in ("thirsty_water_4_8", "not_thirsty_water", "fed_foliage", "walking")}
        for t in range(life + 1):
            pos = traj[t]
            if len(water):
                seen_w[(np.abs(water - pos) <= VIEW).all(1) & (seen_w < 0)] = t
            if len(foliage):
                seen_f[(np.abs(foliage - pos) <= VIEW).all(1) & (seen_f < 0)] = t
            n = need(vit[t, 1], vit[t, 2])
            w_view = len(water) and (np.abs(water - pos) <= VIEW).all(1).any()
            f_view = len(foliage) and (np.abs(foliage - pos) <= VIEW).all(1).any()
            counts["steps"] += 1
            counts["steps_water_in_view"] += bool(w_view)
            d_w = np.abs(water[seen_w >= 0] - pos).sum(1).min() if (seen_w >= 0).any() else None
            d_f = np.abs(foliage[seen_f >= 0] - pos).sum(1).min() if (seen_f >= 0).any() else None
            checks = {
                "thirsty_water_4_8": n == "thirsty" and not w_view and d_w is not None and 4 <= d_w <= 8,
                "not_thirsty_water": n in ("fed", "hungry") and not w_view and d_w is not None and d_w >= 3,
                "fed_foliage": n == "fed" and not f_view and d_f is not None and d_f >= 3,
                "walking": t >= 8 and int(np.abs(traj[t] - traj[t - 8]).sum()) >= 4,
            }
            for k, ok in checks.items():
                if ok and t - last[k] >= FOLLOW:
                    counts[k] += 1
                    last[k] = t
        memory = DrinkMemory()
        for t in np.flatnonzero(np.diff(vit[:, 2]) > 0) + 1:
            memory.drink(int(t), traj[t - 1], water_set)
        home = memory.home()
        if home is not None:
            near = (np.abs(traj - np.asarray(home[0])) <= VIEW).all(1)
            away = 0
            for t in range(1, life + 1):
                if not near[t]:
                    away += 1
                else:
                    if away >= 4 and near[:t - away].any():
                        counts["returns"] += 1
                    away = 0
    if not episodes:
        raise SystemExit(f"{args.episodes_dir}: no episodes below {args.max_episodes}")
    per = 1000 / len(episodes)
    with open(args.out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "episodes", "count", "n", "per_1000_episodes"])
        for k, v in counts.items():
            w.writerow([args.run, len(episodes), k, int(v), f"{v * per:.3f}"])
        w.writerow([args.run, len(episodes), "median_life_steps", float(np.median(life_lengths)), ""])
    print(f"{args.episodes_dir.rstrip('/').split('/')[-2]}  {len(episodes)} episodes, {counts['lives']} lives")
    for k, v in counts.items():
        print(f"  {k:<20s} {v:>9d}   {v * per:>10.0f} per 1,000 episodes")


if __name__ == "__main__":
    main()
