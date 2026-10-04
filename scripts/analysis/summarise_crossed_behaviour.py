"""Summarise the crossed behavioural design (behaviour --design crossed).

    summarise_crossed_behaviour.py <root>            reads <root>/behaviour/*crossed*.csv

Prints, per foliage rule, the need x target interaction on getting closer within the horizon: remembered targets,
the never-seen control and their difference, by recency group and by which target was in view more recently.
"""
import glob
import sys

import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)
root = sys.argv[1]
ORDER = ["273", "271", "310", "313", "5600"]
TARGETS = ["water-food", "unseen_water-food", "remembered-unseen"]

b = pd.concat([pd.read_csv(p) for p in glob.glob(f"{root}/behaviour/*crossed*.csv")])
b["run"] = b.run.str.replace("chain_job_", "")
b = b[(b.metric == "got_closer") & (b.target_distance == "matched") & (b.need == "thirsty-hungry")
      & b.target.isin(TARGETS)]
b["cell"] = b.apply(lambda r: f"{r.value:+.3f} [{r.ci_low:+.3f},{r.ci_high:+.3f}] n={r.n_states}", axis=1)
for rule in sorted(b.foliage_rule.unique()):
    x = b[b.foliage_rule == rule]
    t = x.pivot_table(index=["run", "target_recency", "more_recent"], columns="target", values="cell", aggfunc="first")
    t = t.reindex([(r, g, m) for r in ORDER for g in ("all", "seen_9+_steps_ago") for m in ("any", "water", "food")])
    print(f"\n== foliage rule {rule}: need x target interaction on got_closer, distance-matched")
    print(t[[c for c in TARGETS if c in t]].to_string())
