"""Width: 256-unit twins against their 64-unit partners on the same maps, in the probes and in retention.

    width_pairs.py --twins <probe root> --partners <probe root> [--partners ...]
                   [--twin-retention <csv> ...] [--partner-retention <csv> ...]

Twins and partners are matched by run name with "_h256" removed. --model mlp reads the MLP robustness check instead of
the ridge probes (R.1: does a non-linear probe close the partner-twin gap?). Probes (probe_summary.load): the gain beyond the
frame for the position family and beyond an 8-frame buffer for the memory targets, twin / partner, plus the absolute
errors of the spawn offset and test records - twin and partner have different pools, so their shuffled baselines
differ and the gain alone mixes that in (not probe width: width_matched.py, 2026-10-06) - and the gain beyond a
32-frame buffer where
both pools keep 32 frames. Retention (optional): high minus low body level at horizon 8 and the share of a perturbation
that survives, twin / partner. The analysis behind ledger framing#r-width.
"""
import argparse
import importlib.util
import pathlib

import pandas as pd

_spec = importlib.util.spec_from_file_location("probe_summary",
                                               pathlib.Path(__file__).resolve().parent / "probe_summary.py")
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)


def key(run):
    return run.replace("mt2_s64_", "").replace("_h256", "").replace("_s1", "")


def paired(twin, partner, value):
    t, p = twin.assign(k=twin.run.map(key)), partner.assign(k=partner.run.map(key))
    m = t.merge(p, on=["k", "age", "target"], suffixes=("_256", "_64"))
    m["cell"] = m.apply(lambda r: f"{r[value + '_256']:.2f} / {r[value + '_64']:.2f}", axis=1)
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--twins", action="append", required=True, help="one probe root per twin (repeatable)")
    ap.add_argument("--partners", action="append", required=True)
    ap.add_argument("--model", choices=ps.PROBE_MODELS, default="primary")
    ap.add_argument("--parts", default="position,memory",
                    help="probe families to pair; the MLP check reads the memory targets from the regression MLP and "
                         "the position family from mlp_coord, in two calls (10 Oct)")
    ap.add_argument("--twin-retention", nargs="*", default=[])
    ap.add_argument("--partner-retention", nargs="*", default=[])
    args = ap.parse_args(argv)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    parts = args.parts.split(",")
    if not set(parts) <= {"position", "memory"}:
        raise SystemExit(f"--parts takes position and/or memory, got {args.parts}")
    for part, baselines in (("position", ("frame",)), ("memory", ("buffer8", "buffer32"))):
        if part not in parts:
            continue
        tw, pa = ps.load(args.twins, part), ps.load(args.partners, part)
        # one root may hold both widths (the MLP check, mlp_width_2ca731f): twins are the _h256 runs, partners the rest
        tw, pa = tw[tw.run.str.contains("_h256")], pa[~pa.run.str.contains("_h256")]
        for b in baselines:
            m = paired(ps.gains(tw, part, b, model=args.model), ps.gains(pa, part, b, model=args.model), "gain")
            if m.empty:
                continue
            print(f"\n{part}: gain beyond {b}, 256 units / 64 units")
            print(m.pivot_table(index=["target", "age"], columns="k", values="cell", aggfunc="first").to_string())
            if part == "position":
                s = m[m.target == "spawn_offset"].copy()
                s["errors"] = s.apply(lambda r: f"{r.err_c_x_256:.1f}/{r.err_shuffled_x_256:.1f} | "
                                                f"{r.err_c_x_64:.1f}/{r.err_shuffled_x_64:.1f}  n {r.n_256}|{r.n_64}", axis=1)
                print("\nspawn offset errors, c+obs / shuffled c+obs [256 | 64], test records")
                print(s.pivot_table(index="age", columns="k", values="errors", aggfunc="first").to_string())
    if args.twin_retention or args.partner_retention:
        if not (args.twin_retention and args.partner_retention):
            raise SystemExit("give both --twin-retention and --partner-retention")
        t = pd.concat([pd.read_csv(f) for f in args.twin_retention]).assign(units=256)
        p = pd.concat([pd.read_csv(f) for f in args.partner_retention]).assign(units=64)
        r = pd.concat([t, p])
        r["k"] = r.run.map(key)
        h = r[r.horizon == 8]
        h = h.assign(cell=h.apply(lambda x: f"{x.high_minus_low:+.2f}", axis=1))
        print("\nretention, high minus low at horizon 8: 256 units | 64 units")
        print(h.pivot_table(index=["body", "target", "units"], columns="k", values="cell", aggfunc="first").to_string())
        w = r[(r.target == "nearest_water") & (r.body == "water")]
        print("\nshare that survives (nearest water), 256 | 64, by horizon")
        print(w.pivot_table(index=["horizon", "units"], columns="k", values="gain_real").round(2).to_string())


if __name__ == "__main__":
    main()
