"""How often the replayed run of a pre-return patch repeated the unpatched run up to the patch (Methods, Perceived Body).

    replay_agreement.py --group LABEL=GLOB [--group ...] --out-csv <csv>

collection/intervene.py --eligibility pre_return --replay runs each episode first without patches, to find every agent's
turn home, and then again from the same seeds with the patches. Another agent's patch earlier in the episode can make
the second run part from the first before an agent's own patch; replay_prefix_ok records per event whether the two
runs agreed up to it. Per run (map type and seed; a shard and its continuations <shard>_from<K>.csv pooled, as
prereturn.pooled does), the share of events that agreed. GLOB is a recursive glob of event tables; a table without the
column, or with a missing value in it, stops the script.
"""
import argparse
import glob
import os
import re

import pandas as pd

RUN = re.compile(r"^(mt2_s64_\w+?_s\d+)_(\d{6})_(\w+?)(?:_from\d+)?\.csv$")


def collect(groups):
    rows = []
    for label, pattern in groups:
        paths = sorted(glob.glob(pattern, recursive=True))
        if not paths:
            raise SystemExit(f"{label}: no tables match {pattern}")
        parts = {}
        for p in paths:
            m = RUN.match(os.path.basename(p))
            if m is None:
                raise SystemExit(f"{label}: unexpected table name {p}")
            parts.setdefault((m[1], int(m[2]), m[3]), []).append(p)
        for (run, ckp, design), files in sorted(parts.items()):
            ok = []
            for f in files:
                d = pd.read_csv(f, usecols=lambda c: c == "replay_prefix_ok")
                if "replay_prefix_ok" not in d.columns or d.replay_prefix_ok.isna().any():
                    raise SystemExit(f"{f}: no replay_prefix_ok for every event (not a --replay run?)")
                ok.append(d.replay_prefix_ok.astype(bool))
            ok = pd.concat(ok)
            rows.append({"group": label, "run": run, "ckp": ckp, "design": design, "files": len(files),
                         "events": len(ok), "agreed": int(ok.sum()), "agreed_share": float(ok.mean())})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", action="append", required=True, help="LABEL=GLOB")
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args(argv)
    groups = []
    for g in args.group:
        if "=" not in g:
            raise SystemExit(f"--group {g}: expected LABEL=GLOB")
        groups.append(tuple(g.split("=", 1)))
    out = collect(groups)
    out.to_csv(args.out_csv, index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    print(f"agreed in {out.agreed_share.min():.1%} to {out.agreed_share.max():.1%} of events per run")


if __name__ == "__main__":
    main()
