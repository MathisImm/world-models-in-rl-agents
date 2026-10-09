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
MODELS = {"position": "ridge_coord", "memory": "ridge"}   # the primary probes; --model mlp for the robustness check
PROBE_MODELS = ("primary", "mlp")
MLP_CONTROL_RATIO = 1.05   # see gains(): an MLP shuffled control above this times the constant has overfitted
MLP_MODELS = {"position": "mlp_coord", "memory": "mlp"}   # the non-linear counterparts of MODELS
# A cell is not reported (gain NaN, reason in "flag") when its test split is tiny or its shuffled control has broken
# down: a control cannot be meaningfully worse than predicting a constant, so a shuffled error far above the constant
# predictor's ("none") is a failed fit, and 1 - e(c+X)/e(shuffled) then measures the failure. Found 2026-10-06 on
# structured 16 at age 64: 35 test records, shuffled error 25.5 tiles against 3.59 for the constant, "gain" 0.86.
MIN_TEST_RECORDS = 100
BROKEN_CONTROL_RATIO = 1.5


def load(roots, part):
    files = [f for r in roots for f in glob.glob(os.path.join(r, part, "age_*", "*", "results.csv"))]
    if not files:
        raise SystemExit(f"no {part} results under {roots}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def gains(d, part, baseline, state="c", model="primary"):
    """state: the recurrent input, c or a width-matched projection of it (c_pca64, c_rand64), each against its own
    shuffled version. model: "primary" (coordinate ridge for the position family, ridge for the memory targets) or
    "mlp"; an MLP fitted with several refits is averaged over them. For the position family the MLP is the coordinate
    regression (mlp_coord): the class-based "mlp" there fails the path-plus-spawn control and is refused. An MLP gain is
    also withheld when its shuffled control errs more than MLP_CONTROL_RATIO above the constant predictor - a
    non-linear fit worse than the mean has overfitted its baseline, which inflates the gain (2026-10-08: the class-based
    position MLP erred 28-34 % above it); a baseline that knows nothing lands at the constant within noise, so the
    margin is 5 %. The constant comes from any model's "none" input
    in the loaded roots, so MLP-only rounds are read together with the ridge round of the same runs."""
    if model not in PROBE_MODELS:
        raise ValueError(f"model must be one of {PROBE_MODELS}, got {model!r}")
    x = BASELINES[baseline]
    name = MODELS[part] if model == "primary" else MLP_MODELS[part]
    e = d[(d.metric == "distance_error_tiles") & (d.stratum == "all") & (d.model == name)]
    if e.empty:
        hint = ("; the position-family \"mlp\" in these results is a classifier over cells - rerun with mlp_coord"
                if model == "mlp" and part == "position" and (d.model == "mlp").any() else "")
        raise SystemExit(f"no {name} distance errors in these results{hint}")
    n_col = "n_test" if "n_test" in e.columns else "n"
    # the constant predictor, whatever model the file fitted it under (MLP-only results carry none)
    const = d[(d.metric == "distance_error_tiles") & (d.stratum == "all") & (d.input == "none")]
    const = const.groupby(["run", "fixed_age", "target"]).value.mean()
    rows = []
    for (run, age, target), g in e.groupby(["run", "fixed_age", "target"]):
        v = g.groupby("input").value.mean()   # one row per input, or one per refit
        a, b = f"{state}+{x}", f"{state}_shuffled+{x}"
        row = {"run": run, "age": age, "target": target, "n": int(g[n_col].iloc[0])}
        if a in v and b in v:
            row.update(gain=1 - v[a] / v[b], err_c_x=v[a], err_shuffled_x=v[b])
            constant = const.get((run, age, target), float("nan"))
            row.update(err_constant=constant, flag="")
            if row["n"] < MIN_TEST_RECORDS:
                row.update(gain=float("nan"), flag=f"{row['n']} test records (< {MIN_TEST_RECORDS})")
            elif constant == constant and v[b] > BROKEN_CONTROL_RATIO * constant:
                row.update(gain=float("nan"), flag=f"broken control: shuffled {v[b]:.2f} > {BROKEN_CONTROL_RATIO} x "
                                                   f"constant {constant:.2f}")
            elif model == "mlp" and constant == constant and v[b] > MLP_CONTROL_RATIO * constant:
                row.update(gain=float("nan"), flag=f"MLP control above the constant: shuffled {v[b]:.2f} > "
                                                   f"{MLP_CONTROL_RATIO} x constant {constant:.2f}")
            elif constant != constant:
                row["flag"] = "unchecked: no constant baseline in these results"
        else:
            row.update(gain=float("nan"), err_c_x=float("nan"), err_shuffled_x=float("nan"), err_constant=float("nan"),
                       missing=f"{a}/{b}", flag=f"missing {a}/{b}")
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
    ap.add_argument("--state", default="c", help="c, or a width-matched projection of it (c_pca64, c_rand64)")
    ap.add_argument("--model", choices=PROBE_MODELS, default="primary",
                    help="primary (ridge / coordinate ridge) or the MLP robustness check")
    args = ap.parse_args(argv)
    baseline = args.baseline or ("frame" if args.part == "position" else "buffer8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 2000)
    d = load(args.root, args.part)
    g = gains(d, args.part, baseline, state=args.state, model=args.model)
    print(f"gain of {args.state} beyond {baseline} ({BASELINES[baseline]}), {args.part}, {args.model} probe")
    print(g.pivot_table(index=["target", "age"], columns="run", values="gain").round(2).to_string())
    print("\nerrors (tiles) and test records")
    print(g.round(2).to_string(index=False))
    flagged = g[g.flag.fillna("").str.len() > 0] if "flag" in g else g.iloc[:0]
    if len(flagged):
        print("\nnot reported (gain set to NaN) or unchecked")
        print(flagged[["run", "age", "target", "n", "err_c_x", "err_shuffled_x", "err_constant", "flag"]]
              .round(2).to_string(index=False))
    if args.specificity:
        if args.part != "memory":
            raise SystemExit("--specificity needs --part memory")
        print("\nresource specificity (opposite directions)")
        print(specificity(d, baseline).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
