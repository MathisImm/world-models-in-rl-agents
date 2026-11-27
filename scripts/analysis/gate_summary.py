"""Tables of gate-attribution results across runs: how strongly the body moves each gate, and where the change lands.

    gate_summary.py <gate_pathway output .txt> [...] [--csv <out.csv>]

Reads the job outputs of gate_pathway.py (one file per run and checkpoint, named ..._<run>_<6-digit update>.txt) and
prints, per run:

  * how much each gate follows the observation against its own recurrence (x / h, section 1);
  * per body value (its 10th -> 90th percentile levels), each gate's change (since 27 Nov 2026 the root-mean-square
    over units in each unit's sd, "per unit"; outputs written before lack that column and stop the script), the share of
    each route's effect on h in the move head's subspace, and the change of the move logits (section 2);
  * the band an unrelated direction scores on that share (chance).

Then the ranges over runs that the text quotes. --csv writes the long table (one row per run, body value and route).
A file that lacks a section, did not finish (no "end=" line) or repeats a run stops the script. The analysis behind
the Act 3 gate sentence and Supplementary S2.9 (five B seeds at update 2,000, 8 October).
"""
import argparse
import os
import re

import pandas as pd

GATES = ["input", "forget", "candidate", "output"]
BODY = ["water", "food", "hp"]
NUM = r"(-?[\d.]+)"


def parse(path):
    """One gate_pathway.py output -> (per-gate x/h rows, per-route rows, chance band)."""
    text = open(path).read()
    if not re.search(r"^end=", text, re.M):
        raise SystemExit(f"{path}: no 'end=' line - the job did not finish")
    head = re.search(r"^(\S+): (\d+) states, hidden (\d+), move subspace rank (\d+)$", text, re.M)
    ckpt = re.search(r"_(\d{6})\.txt$", os.path.basename(path))
    if not head or not ckpt:
        raise SystemExit(f"{path}: no run header, or no 6-digit update in the file name")
    run, update = head.group(1), int(ckpt.group(1))
    listen = []
    for g in GATES:
        m = re.search(rf"^\s+{g}\s+{NUM}\s+{NUM}\s+{NUM}$", text, re.M)
        if not m:
            raise SystemExit(f"{path}: section 1 lacks the {g} gate")
        listen.append(dict(run=run, update=update, gate=g, sd_from_x=float(m.group(1)), sd_from_h=float(m.group(2)),
                           x_over_h=float(m.group(3))))
    chance = re.search(rf"would score {NUM} \[{NUM}, {NUM}\]", text)
    if not chance:
        raise SystemExit(f"{path}: no chance band")
    band = tuple(float(v) for v in chance.groups())
    routes = []
    blocks = re.split(r"^\s+(water|food|hp): ", text, flags=re.M)
    found = dict(zip(blocks[1::2], blocks[2::2]))
    for b in BODY:
        if b not in found:
            raise SystemExit(f"{path}: section 2 lacks {b}")
        block = found[b]
        lv = re.match(rf"{NUM} -> {NUM}", block)
        logits = re.search(rf"mean \|change\| {NUM}", block)
        every = re.search(rf"all four gates\s+-\s+-\s+-\s+{NUM}\s+{NUM}", block)
        if not lv or not logits or not every:
            raise SystemExit(f"{path}: {b} lacks its levels, the logit change or the all-gates row")
        common = dict(run=run, update=update, body=b, low=float(lv.group(1)), high=float(lv.group(2)),
                      logit_change=float(logits.group(1)))
        routes.append(dict(common, route="all", d_pre=float("nan"), vs_sd=float("nan"), per_unit=float("nan"),
                           dh=float(every.group(1)),
                           in_move=float(every.group(2))))
        for g in GATES:
            m = re.search(rf"{g} gate only\s+{NUM}\s+{NUM}\s+{NUM}\s+{NUM}\s+{NUM}", block)
            if not m:
                raise SystemExit(f"{path}: {b} lacks the {g} gate row")
            routes.append(dict(common, route=g, d_pre=float(m.group(1)), vs_sd=float(m.group(2)),
                               per_unit=float(m.group(3)), dh=float(m.group(4)), in_move=float(m.group(5))))
    return listen, routes, band


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--csv", help="write the long table here")
    args = ap.parse_args(argv)
    listen, routes, bands = [], [], []
    for f in sorted(args.files):
        lr, rr, band = parse(f)
        listen += lr
        routes += rr
        bands.append(dict(run=lr[0]["run"], update=lr[0]["update"], mean=band[0], lo=band[1], hi=band[2]))
    L, R, B = pd.DataFrame(listen), pd.DataFrame(routes), pd.DataFrame(bands)
    if B.duplicated(["run", "update"]).any():
        raise SystemExit("a run and update appear twice")
    pd.set_option("display.width", 200)
    print(f"{len(B)} runs: " + ", ".join(f"{r} @ {u}" for r, u in zip(B["run"], B["update"])))
    print("\n1. observation against recurrence (x / h, sd of the induced pre-activation)")
    print(L.pivot(index=["run", "update"], columns="gate", values="x_over_h")[GATES].round(2).to_string())
    print("\n2. per body value: each gate's change, root-mean-square over units in each unit's sd (10th -> 90th percentile)")
    g = R[R.route != "all"]
    print(g.pivot_table(index=["run", "update", "body", "low", "high"], columns="route", values="per_unit")[GATES]
          .round(2).to_string())
    print("\n   share of the effect on h in the move head's subspace (all = the four gates together)")
    print(R.pivot_table(index=["run", "update", "body"], columns="route", values="in_move")[["all"] + GATES]
          .round(3).to_string())
    print("\n   chance band (an unrelated direction):")
    print(B.round(3).to_string(index=False))
    print("\nranges over runs (as quoted in the text)")
    for b in BODY:
        gb, ab = g[g.body == b], R[(R.body == b) & (R.route == "all")]
        lows = sorted(set(gb.low))
        print(f"  {b} ({'-'.join(f'{v:g}' for v in (lows[0], lows[-1])) if len(lows) > 1 else f'{lows[0]:g}'}"
              f" -> {'/'.join(f'{v:g}' for v in sorted(set(gb.high)))}): every gate {gb.per_unit.min():.2f}-"
              f"{gb.per_unit.max():.2f} sd per unit; in move per gate {gb.in_move.min():.2f}-{gb.in_move.max():.2f}, "
              f"all four {ab.in_move.min():.2f}-{ab.in_move.max():.2f}; logit change {ab.logit_change.min():.2f}-"
              f"{ab.logit_change.max():.2f}")
    print(f"  chance band: mean {B['mean'].min():.2f}-{B['mean'].max():.2f}, interval [{B.lo.min():.2f}, "
          f"{B.hi.max():.2f}]")
    print(f"  observation against recurrence: {L.x_over_h.min():.1f}-{L.x_over_h.max():.1f}x")
    inside = R.in_move.between(B.lo.min(), B.hi.max())
    print(f"  routes inside the chance band: {int(inside.sum())} of {len(R)}")
    if args.csv:
        R.to_csv(args.csv, index=False, lineterminator="\n")
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
