"""Does the course turn by the angle the trace is rotated? The rotated arm of the path fade, read as Fig. 1b draws it.

    rotation_follow.py <path-fade csv> [<path-fade csv> ...] --out-csv <csv> [--step 8] [--bins 8] [--toward]

The rotated ("scramble") arm of collection/intervene.py --experiment fade --edit-target past_offset_8 rotates the
decoded 8-step offset by an angle drawn uniformly from the full circle, so the trace says the agent came from a place
it never stood. If the policy keeps moving away from where its trace says it came from, its course turns by that angle.
For each rotated event: the planted rotation, i.e. the angle from the direction away from the true past (the reverse
of the true 8-step offset, the heading the agent had been travelling) to the direction away from the planted past
(the reverse of the installed offset); and the course turn, the angle from the same original heading to the net
displacement over the first --step follow steps (events that end where they started, or die, are dropped).

Per run (shards pooled, necessity.pooled_runs), need and bin of the planted rotation (--bins equal bins over the circle):
the circular mean course turn (degrees, 0-360), its mean resultant length R (1: every agent turns the same way; 0: no
common turn) and the number of events. Per run and need, also the mean absolute deviation of the binned turn from the
planted rotation (0: the course follows the rotation exactly; 90: no relation for a uniform angle). A run without a
rotated arm, or without the logged offsets, stops the script (12 October 2026; replaces the difference of cosines
"turn_toward_installed" of path_fade.py in Fig. 3b, whose value is not zero without steering for agents walking back).

--toward (20 October 2026): the offset is to a place the agent heads for, not where it came from - the main-water fade
(--edit-target home_offset), whose rotated arm turns the remembered offset to the main water. The original heading is
then toward the true place and the planted direction toward the installed offset; the planted rotation is the same
angle either way, and a course that follows the memory turns by it.
"""
import argparse
import importlib.util
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def _module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


pf = _module("path_fade")
nec = pf.nec


def angle(v):
    return np.arctan2(v[:, 1], v[:, 0])


def events(d, step, toward=False):
    """(planted rotation, course turn) in radians in [0, 2 pi), and the need, for the rotated events of one run; the
    heading is away from the remembered past (a path offset) or, toward=True, toward the remembered place."""
    d = d[d.arm == "scramble"]
    if d.empty:
        raise SystemExit("no rotated (scramble) events")
    for col in ("own_dr", "own_dc", "injected_dr", "injected_dc"):
        if col not in d:
            raise SystemExit(f"rotated events lack {col}")
    net = pf.positions(d, step)[:, -1, :]
    own = d[["own_dr", "own_dc"]].to_numpy(float)
    planted = d[["injected_dr", "injected_dc"]].to_numpy(float)
    ok = np.isfinite(net).all(1) & (np.linalg.norm(net, axis=1) > 0) & (np.linalg.norm(own, axis=1) > 0)
    sign = 1.0 if toward else -1.0
    heading = angle(sign * own)
    theta = (angle(sign * planted) - heading) % (2 * np.pi)
    turn = (angle(net) - heading) % (2 * np.pi)
    return theta[ok], turn[ok], d.need.to_numpy()[ok]


def summarise(name, d, step, nbins, toward=False):
    theta, turn, need = events(d, step, toward)
    edges = np.linspace(0, 2 * np.pi, nbins + 1)
    rows = []
    for n_ in sorted(set(need)):
        for k in range(nbins):
            sel = (need == n_) & (theta >= edges[k]) & (theta < edges[k + 1])
            if not sel.any():
                raise SystemExit(f"{name}: no {n_} events with a planted rotation in bin {k}")
            z = np.exp(1j * turn[sel]).mean()
            rows.append({"run": name, "need": n_, "step": step, "bin": k,
                         "planted_deg": float(np.rad2deg((edges[k] + edges[k + 1]) / 2)),
                         "turn_deg": float(np.rad2deg(np.angle(z)) % 360), "R": float(abs(z)), "events": int(sel.sum())})
    out = pd.DataFrame(rows)
    dev = out.assign(dev=lambda x: np.abs((x.turn_deg - x.planted_deg + 180) % 360 - 180))
    return out, dev.groupby(["run", "need"]).dev.mean().rename("mean_abs_deviation_deg").reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--toward", action="store_true", help="the offset is to a place the agent heads for (main water)")
    args = ap.parse_args(argv)
    parts, devs = [], []
    for name, d in nec.pooled_runs(args.csvs):
        out, dev = summarise(name, d, args.step, args.bins, args.toward)
        parts.append(out)
        devs.append(dev)
    out, dev = pd.concat(parts), pd.concat(devs)
    out.to_csv(args.out_csv, index=False)
    pd.set_option("display.width", 200)
    print(f"course turn against the planted rotation, step {args.step} (circular means; R in brackets)")
    print(out.assign(cell=lambda x: x.turn_deg.round(0).astype(int).astype(str) + " (" + x.R.round(2).astype(str) + ")")
          .pivot_table(index=["run", "planted_deg"], columns="need", values="cell", aggfunc="first").to_string())
    print("\nmean absolute deviation of the turn from the planted rotation (degrees)")
    print(dev.pivot(index="run", columns="need", values="mean_abs_deviation_deg").round(1).to_string())
    print(f"wrote {args.out_csv}")


if __name__ == "__main__":
    main()
