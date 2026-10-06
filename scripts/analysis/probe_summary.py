"""Tables of probe-round results: the gain of c beyond a baseline, the errors behind it, and resource specificity.

    probe_summary.py --root <probe-round dir> [--root ...] --part position|memory
                     [--baseline frame|buffer8|buffer16|buffer32] [--specificity]

Reads every <root>/<part>/age_*/<run>/results.csv (episode_probes or memory_probes). For each run, fixed age and
target: the relative gain g = 1 - e(c+X)/e(c_shuffled+X), with e the mean distance error on the test maps (coordinate
ridge for the position family, ridge for the memory targets), next to both errors and the number of test records.
X is the current observation (frame) or an observation buffer of 8, 16 or 32 frames. Runs whose results lack the
inputs of the chosen baseline are reported as missing, not skipped silently.

--specificity (memory part): the share of predictions nearer the probe's own resource than the other, on records
where the remembered water and foliage lie in opposite directions, for c+X and c_shuffled+X, with its chance level
and the number of records.

This is the analysis behind the probe-round, regrowth and density tables of 5-6 October (ledger framing#r-probe-round,
framing#r-regrowth).
"""
import argparse
import glob
import os

import pandas as pd

BASELINES = {"frame": "obs", "buffer8": "obs_hist8", "buffer16": "obs_hist16", "buffer32": "obs_hist32"}
MODELS = {"position": "ridge_coord", "memory": "ridge"}


def load(roots, part):
    files = [f for r in roots for f in glob.glob(os.path.join(r, part, "age_*", "*", "results.csv"))]
    if not files:
        raise SystemExit(f"no {part} results under {roots}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def gains(d, part, baseline, state="c"):
    """state: the recurrent input, c or a width-matched projection of it (c_pca64, c_rand64), each against its own
    shuffled version."""
    x = BASELINES[baseline]
    e = d[(d.metric == "distance_error_tiles") & (d.stratum == "all") & (d.model == MODELS[part])]
    n_col = "n_test" if "n_test" in e.columns else "n"
    rows = []
    for (run, age, target), g in e.groupby(["run", "fixed_age", "target"]):
        v = g.set_index("input").value
        a, b = f"{state}+{x}", f"{state}_shuffled+{x}"
        row = {"run": run, "age": age, "target": target, "n": int(g[n_col].iloc[0])}
        if a in v and b in v:
            row.update(gain=1 - v[a] / v[b], err_c_x=v[a], err_shuffled_x=v[b])
        else:
            row.update(gain=float("nan"), err_c_x=float("nan"), err_shuffled_x=float("nan"), missing=f"{a}/{b}")
        rows.append(row)
    return pd.DataFrame(rows)


def specificity(d, baseline):
    x = BASELINES[baseline]
    s = d[(d.metric == "closer_to_target_than_other_resource") & (d.stratum == "opposite_directions")
          & d.input.isin([f"c+{x}", f"c_shuffled+{x}"])]
    return s[["run", "fixed_age", "target", "input", "value", "chance", "n"]].sort_values(
        ["target", "run", "fixed_age", "input"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", action="append", required=True)
    ap.add_argument("--part", choices=sorted(MODELS), required=True)
    ap.add_argument("--baseline", choices=sorted(BASELINES), default=None,
                    help="default: frame for position, buffer8 for memory")
    ap.add_argument("--specificity", action="store_true")
    args = ap.parse_args(argv)
    baseline = args.baseline or ("frame" if args.part == "position" else "buffer8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 2000)
    d = load(args.root, args.part)
    g = gains(d, args.part, baseline)
    print(f"gain of c beyond {baseline} ({BASELINES[baseline]}), {args.part}")
    print(g.pivot_table(index=["target", "age"], columns="run", values="gain").round(2).to_string())
    print("\nerrors (tiles) and test records")
    print(g.round(2).to_string(index=False))
    if args.specificity:
        if args.part != "memory":
            raise SystemExit("--specificity needs --part memory")
        print("\nresource specificity (opposite directions)")
        print(specificity(d, baseline).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
