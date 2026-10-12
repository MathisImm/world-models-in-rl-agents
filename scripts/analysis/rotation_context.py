"""Where do agents go when the path trace is rotated, and what do the read-outs say at the edit? By need.

    rotation_context.py <path-fade csv> [<path-fade csv> ...]

On the rotated ("scramble") arm of the path fade (collection/intervene.py --experiment fade --edit-target
past_offset_8), per run (shards pooled, necessity.pooled_runs) and need, the course over the first 8 follow steps
(net displacement, as in path_fade.positions) is compared with three directions at the event: toward the true past
position (own offset), toward the planted past position (installed offset) and toward the main water (home offset;
events without a main water dropped for that column). Cosines, mean over events. Also, at the event step, the angle
between each read-out and the true and the planted offsets: the c read-out after the edit (the edit's own check) and
the h read-out after it (the edit writes c only). 12 October 2026: why fed agents turn back whatever the rotation.
"""
import argparse
import importlib.util
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("path_fade", os.path.join(HERE, "path_fade.py"))
pf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pf)
nec = pf.nec
STEP = 8


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def cos(a, b):
    return (unit(a) * unit(b)).sum(1)


def context(name, d):
    d = d[d.arm == "scramble"]
    if d.empty:
        raise SystemExit(f"{name}: no rotated events")
    get = lambda p: d[[f"{p}_dr", f"{p}_dc"]].to_numpy(float)
    net = pf.positions(d, STEP)[:, -1, :]
    own, planted, home = get("own"), get("injected"), get("home")
    c_after, h_after = get("decoded_after"), get("decoded_h_after")
    moved = np.isfinite(net).all(1) & (np.linalg.norm(net, axis=1) > 0)
    has_home = np.isfinite(home).all(1) & (np.linalg.norm(home, axis=1) > 0)
    rows = []
    for need in sorted(set(d.need)):
        m = (d.need == need).to_numpy()
        a, h_ = m & moved, m & moved & has_home
        rows.append({"run": name, "need": need, "events": int(a.sum()),
                     "course_to_true_past": cos(net[a], own[a]).mean(),
                     "course_to_planted_past": cos(net[a], planted[a]).mean(),
                     "course_to_main_water": cos(net[h_], home[h_]).mean() if h_.any() else np.nan,
                     "c_readout_to_true": cos(c_after[m], own[m]).mean(),
                     "c_readout_to_planted": cos(c_after[m], planted[m]).mean(),
                     "h_readout_to_true": cos(h_after[m], own[m]).mean(),
                     "h_readout_to_planted": cos(h_after[m], planted[m]).mean()})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    args = ap.parse_args(argv)
    rows = [r for name, d in nec.pooled_runs(args.csvs) for r in context(name, d)]
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(t.round(2).to_string(index=False))
    print("\nmean over runs")
    print(t.drop(columns=["run"]).groupby("need").mean().round(2).to_string())


if __name__ == "__main__":
    main()
