"""How often the 10-standard-deviation limit on a write touched the fades, and how often the unedited fade drifted
from its shadow (Methods, State Edits; results tree R.6).

    edit_limit_shares.py --group LABEL=GLOB [--group LABEL=GLOB ...] --without-skip-file {fail,exclude}
                         [--out-csv <csv>]

collection/intervene.py --experiment fade draws one edit per eligible event (a fade at one alpha, the blind write or
the rotation). Before the edit is drawn, an event is skipped when the largest write any edit could need there exceeds
--max-whitened; the run counts these in <table>.skipped.json, written when the run finishes. During a held edit, a
step whose write would exceed the limit ends the hold (hold_ended_at, logged; the event stays in the table).

Per event table (one shard of one network) this reads the events, the skipped count and the ended holds, and per
group and network (map, seed, update, from the file name mt2_s64_<map>_s<seed>_<update>_...) reports:

  skipped share   skipped / (skipped + events), over the shards that have a skip file;
  ended share     events whose hold ended early / events, per edit and over the fade and rotation edits;
  shadow share    alpha = 0 events whose largest gap to the shadow (shadow_gap_max, |c - c_shadow| / max(1, |c_shadow|)
                  over the hold) exceeds SHADOW_TOLERANCE / alpha = 0 events with a recorded gap. Tables collected
                  before 7 Oct 2026 have no shadow_gap_max (a drifting event then stopped the shard); they are left
                  out of this share only, and a network with no recorded gap has none.

A shard whose job stopped before the end has no skip file. With --without-skip-file fail such a shard stops the
script; with exclude it is listed and left out of the skipped share only (its events still count for the ended
share). Printed: per group the range over networks of both shares, and the shards without a skip file.
"""
import argparse
import glob
import json
import os
import re

import pandas as pd

NAME = re.compile(r"mt2_s64_(\w+?)_s(\d+)_(\d{6})_")
HELD = ("fade_000", "fade_025", "fade_050", "fade_075", "fade_100", "scramble", "blind")
SHADOW_TOLERANCE = 1e-3   # collection/intervene.py SHADOW_TOLERANCE


def network(path):
    m = NAME.search(os.path.basename(path))
    if m is None:
        raise SystemExit(f"cannot read map, seed and update from {path}")
    return m[1], int(m[2]), int(m[3])


def shard(path):
    """Events per edit, ended holds per edit and the skipped count (None without a skip file) of one table."""
    header = pd.read_csv(path, nrows=0).columns
    gap_logged = "shadow_gap_max" in header
    d = pd.read_csv(path, usecols=["arm", "hold_ended_at"] + (["shadow_gap_max"] if gap_logged else []),
                    low_memory=False)
    if d.empty:
        raise SystemExit(f"{path}: no events")
    unknown = set(d.arm) - set(HELD)
    if unknown:
        raise SystemExit(f"{path}: edits {sorted(unknown)} are not fade-experiment edits")
    ended = d.hold_ended_at.notna()
    per_arm = pd.DataFrame({"events": d.groupby("arm").size(), "ended": ended.groupby(d.arm).sum()})
    if gap_logged:
        gap = pd.to_numeric(d.shadow_gap_max, errors="coerce")
        measured = gap.notna() & (d.arm == "fade_000")
        if gap.notna().sum() != measured.sum():
            raise SystemExit(f"{path}: shadow gaps recorded on edited events")
        per_arm["gap_measured"] = measured.groupby(d.arm).sum()
        per_arm["gap_flagged"] = (measured & (gap > SHADOW_TOLERANCE)).groupby(d.arm).sum()
    else:
        per_arm["gap_measured"] = per_arm["gap_flagged"] = 0
    per_arm = per_arm.reset_index()
    side = path + ".skipped.json"
    skipped = None
    if os.path.exists(side):
        with open(side) as fh:
            info = json.load(fh)
        if "skipped_events" not in info:
            raise SystemExit(f"{side}: no skipped_events")
        skipped = int(info["skipped_events"])
    return per_arm, skipped


def collect(groups, without_skip_file):
    rows, missing = [], []
    for label, pattern in groups:
        paths = sorted(p for p in glob.glob(pattern, recursive=True) if p.endswith(".csv"))
        if not paths:
            raise SystemExit(f"group {label}: no event tables match {pattern}")
        for p in paths:
            per_arm, skipped = shard(p)
            if skipped is None:
                if without_skip_file == "fail":
                    raise SystemExit(f"{p}: no skip file (the job stopped before writing it); "
                                     f"rerun with --without-skip-file exclude to list such shards")
                missing.append((label, p, int(per_arm.events.sum())))
            m, s, u = network(p)
            rows.append(per_arm.assign(group=label, map=m, seed=s, update=u, shard=os.path.basename(p),
                                       skipped=skipped, has_skip_file=skipped is not None))
    return pd.concat(rows, ignore_index=True), missing


def per_network(d):
    """One row per group and network: events, skipped (shards with a skip file), the two shares."""
    keys = ["group", "map", "seed", "update"]
    shards = d.groupby(keys + ["shard"]).agg(events=("events", "sum"), ended=("ended", "sum"),
                                             gap_measured=("gap_measured", "sum"), gap_flagged=("gap_flagged", "sum"),
                                             skipped=("skipped", "first"), has=("has_skip_file", "first"))
    shards = shards.reset_index()
    with_file = shards[shards.has]
    sk = with_file.groupby(keys).agg(events_skipfile=("events", "sum"), skipped=("skipped", "sum"))
    allev = shards.groupby(keys).agg(events=("events", "sum"), ended=("ended", "sum"), shards=("shard", "nunique"),
                                     gap_measured=("gap_measured", "sum"), gap_flagged=("gap_flagged", "sum"))
    out = allev.join(sk, how="left").reset_index()
    out["skipped_share"] = out.skipped / (out.skipped + out.events_skipfile)
    out["ended_share"] = out.ended / out.events
    out["shadow_share"] = (out.gap_flagged / out.gap_measured).where(out.gap_measured > 0)
    return out


def report(net, d, missing):
    lines = []
    for label, g in net.groupby("group", sort=False):
        sk, en = g.skipped_share.dropna(), g.ended_share
        lines.append(f"== {label}: {len(g)} networks, {int(g.events.sum())} events")
        lines.append(f"   skipped share {sk.min():.4f} to {sk.max():.4f} (pooled "
                     f"{g.skipped.sum() / (g.skipped.sum() + g.events_skipfile.sum()):.4f})"
                     if len(sk) else "   skipped share: no shard has a skip file")
        lines.append(f"   ended share   {en.min():.4f} to {en.max():.4f} (pooled {g.ended.sum() / g.events.sum():.4f})")
        sh = g.shadow_share.dropna()
        lines.append(f"   shadow share  {sh.min():.5f} to {sh.max():.5f} ({int(g.gap_flagged.sum())} of "
                     f"{int(g.gap_measured.sum())} alpha = 0 events; {len(g) - len(sh)} networks without a recorded gap)"
                     if len(sh) else "   shadow share: no recorded gap")
        arms = d[d.group == label].groupby("arm")[["events", "ended"]].sum()
        lines.append("   ended per edit: " + ", ".join(f"{a} {r.ended / r.events:.4f}" for a, r in arms.iterrows()))
    if missing:
        lines.append(f"-- {len(missing)} shards without a skip file, left out of the skipped share:")
        lines += [f"   {label}: {os.path.basename(p)} ({n} events)" for label, p, n in missing]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", action="append", required=True, help="LABEL=GLOB of fade event tables")
    ap.add_argument("--without-skip-file", choices=("fail", "exclude"), required=True)
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args(argv)
    groups = []
    for g in args.group:
        if "=" not in g:
            raise SystemExit(f"--group needs LABEL=GLOB, got {g!r}")
        groups.append(tuple(g.split("=", 1)))
    d, missing = collect(groups, args.without_skip_file)
    net = per_network(d)
    if args.out_csv:
        net.to_csv(args.out_csv, index=False)
    print(report(net, d, missing))


if __name__ == "__main__":
    main()
