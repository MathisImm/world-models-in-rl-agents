"""Do agents stop to drink or eat? Stillness at harvest steps against all steps.

    harvest_pauses.py --episodes-dir <pool> [--max-episodes 400]

For every life: the share of steps on which the agent does not change cell; at every step where water (food) rises,
whether it stood still on that step and on the next; and the length of runs of consecutive rising steps (bouts).
A drinking pause is a cue a path code can carry (a place where the agent stopped), so it bears on how far resource
identity in the probes can be told from the path (2026-10-06: on B 57 % of drinking steps are still against 17 % of
all steps; eating 19 %, single-step).
"""
import argparse
import glob
import os
from collections import Counter

import numpy as np
import torch


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--max-episodes", type=int, default=400)
    args = ap.parse_args(argv)
    files = sorted(glob.glob(os.path.join(args.episodes_dir, "episode_*.pt")))[:args.max_episodes]
    if not files:
        raise SystemExit(f"no episode files in {args.episodes_dir}")
    st, bout, steps, still = Counter(), Counter(), 0, 0
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=False)
        for a in d["agents"].values():
            tr, vi = a["trajectory"].numpy(), a["vitals"].numpy()
            same = np.r_[False, np.all(tr[1:] == tr[:-1], axis=1)]
            steps += len(tr) - 1
            still += int(same[1:].sum())
            for res, col in (("water", 2), ("food", 1)):
                rise = np.where(np.diff(vi[:, col]) > 0)[0] + 1
                for t in rise:
                    st[(res, "n")] += 1
                    st[(res, "still_on")] += int(same[t])
                    st[(res, "still_after")] += int(t + 1 < len(tr) and same[t + 1])
                if len(rise):
                    for run in np.split(rise, np.where(np.diff(rise) > 1)[0] + 1):
                        bout[(res, min(len(run), 4))] += 1
    print(f"{len(files)} episodes; agents stand still on {still / steps:.0%} of all steps")
    for res in ("water", "food"):
        n = st[(res, "n")]
        b = sum(v for k, v in bout.items() if k[0] == res)
        print(f"{res}: {n} rises; still on the rise step {st[(res, 'still_on')] / n:.0%}, "
              f"on the next step {st[(res, 'still_after')] / n:.0%}; consecutive rising steps per bout 1/2/3/4+: "
              + " / ".join(f"{bout[(res, k)] / b:.0%}" for k in (1, 2, 3, 4)))


if __name__ == "__main__":
    main()
