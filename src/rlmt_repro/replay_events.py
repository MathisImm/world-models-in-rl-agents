"""Which events of an intervention table are analysed when the run was replayed (intervene.py --replay; 23 Nov 2026).

A --replay run plays each episode first without interventions and then again from the same seeds with them, so that an
event can be timed by what the unintervened run did (the turn of a trip). Another agent's earlier intervention can make
the second run part from the first before an agent's own event; replay_prefix_ok records whether the agent's positions
in the two runs agreed up to it. Only agreeing events are analysed: one that departed is no longer at the step its
event was timed by, and the agent's unintervened future is not known. Whether an event agreed is settled before its own
intervention, so leaving the others out treats every arm alike. replay_agreement.py reports the shares on the raw
tables (Methods, Perceived Body).
"""


def agreed(d, name):
    """The events of table `d` that are analysed: all of a run without --replay (replay_prefix_ok blank), else those
    with replay_prefix_ok == 1. A table without the column, or with it blank for some events only, is refused."""
    if "replay_prefix_ok" not in d.columns:
        raise SystemExit(f"{name}: no replay_prefix_ok column, so it is not known whether the run was replayed")
    blank = d.replay_prefix_ok.isna()
    if blank.all():
        return d
    if blank.any():
        raise SystemExit(f"{name}: replay_prefix_ok is blank for {int(blank.sum())} of {len(d)} events only")
    return d[d.replay_prefix_ok == 1].reset_index(drop=True)
