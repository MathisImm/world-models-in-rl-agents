"""The numbers drawn in Fig. 3 (Act 2), as tidy CSVs, from the collected paper results.

    figdata_act2.py --results <Paper/paper_results> --out-dir <dir> (--all | --only <file>,...) --workers N

Each output is built from units with their own generators (figdata_units.py, 22 Nov), so one file can be rebuilt alone
and the intervals do not depend on what else is built; --only c_home_first_drink rebuilds Fig. 3c's file only.

Through the analysis scripts' own summaries (necessity.summarise, path_fade.summarise, position_edit.release), with
the settings of the reported reads (follow step 8, ended holds kept, shadow-drift events kept):

  b_path.csv       forward progress per arm (alpha ladder, blind, scramble) and the share accounted for, per seed and
                   need, B at 2,000
  b_rotation.csv   the course turn against the planted rotation (rotation_follow.summarise, step 8, eight bins), per
                   seed and need, on the four maps (Fig. 3b: structured 64)
  c_home_arrival.csv  the main-water fade's events: reached the main water by follow step 4, 8 and 16 (first passage,
                   as Fig. 4b, d), per need, arm and seed, slope on alpha, blind and scramble against alpha = 0 (18 Oct)
  c_home_first_drink.csv  the same events, the first drink within follow step 4, 8 and 16 taken at the main water
                   (prereturn.first_drink_at_home) (Fig. 3c since 19 Oct)
  c_home.csv       the same for the main-water fade (II.2.f/g), per seed and need: drinking (drank) and the heading
                   toward the main water (toward_own; the supplement)
  c_home*.csv come from the fade on trips since 27 Nov (home_fade_trip_367a041, --eligibility on_trip; II.2.i): thirsty
                   and hungry-and-fed agents, eight shards each per seed; before, from events not tied to a trip
                   (home_fade_60f1acb, home_fade_consumption_c5faa79, home_fade_needs_5d0b038)
  d_edit.csv       walk-back against the false shift per follow step and arm, released and held, per seed
  d_maps_training.csv  the path fade over training on the four maps of Fig. 2d, seeds 1-3, updates 25-2,000: forward
                   progress per arm and the share accounted for at follow step 8, per seed and need (Fig. 3d, 14 Oct)
  f_maps.csv       the path fade at 2,000 on B, structured 45 and unstructured 64 and 45, five seeds each: forward
                   progress per arm, the share accounted for and the scramble turn at follow step 8
Shards of one run are pooled as the analyses pool them (necessity.pooled_runs): stopped shards and their continuations
(<shard>_from<K>.csv) together. Missing files stop the script (2026-10-08). 26 Nov: c_water, d_training and e_training,
read by nothing the paper reports, are no longer written, nor the nearest-water fade units they read.
"""
import glob
import importlib.util
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.join(os.path.dirname(HERE), "analysis")
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from figdata_units import Unit, build, parse_args   # noqa: E402


def _module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ANALYSIS, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


nec = _module("necessity")
pf = _module("path_fade")
pr = _module("prereturn")
pe = _module("position_edit")
rf = _module("rotation_follow")
STEP = 8
HOME_METRICS = ("drank", "toward_own")   # c_home: drinking and the heading toward the main water (the faded target)
MAP_CKPS = [25, 50, 100, 200, 400, 1000]   # d_maps_training: updates read before 2,000 (as Fig. 2d)
MAP_SEEDS = [1, 2, 3]
FILL_CKPS = [500, 750]   # d_maps_training: updates 500 and 750 on all four maps (fill_500_750_1e21be6, 21 Nov)
ARRIVAL_STEPS = (4, 8, 16)   # c_home_arrival: reached the main water by these follow steps (18 Oct)
FIRST_DRINK_STEPS = (4, 8, 16)   # c_home_first_drink: the first drink by these follow steps (19 Oct)


def files(pattern, at_least=1):
    found = sorted(glob.glob(pattern))
    if len(found) < at_least:
        raise SystemExit(f"expected at least {at_least} files for {pattern}, found {len(found)}")
    return found


def item(results, section, place, name):
    path = os.path.join(results, section, place, name, "raw", "interventions")
    if not os.path.isdir(path):
        raise SystemExit(f"{path} missing: collect it first (collect_paper_results.py)")
    return path


def one_run(paths):
    runs = nec.pooled_runs(paths)
    if len(runs) != 1:
        raise SystemExit(f"expected one run in {paths[:2]}..., got {[r for r, _ in runs]}")
    name, d = runs[0]
    d, _ = nec.ended_holds(d, "keep", name)
    return name, nec.shadow_drift(d, "keep", name)


def path_rows(paths, rng, seed, ckp, steps=(STEP,)):
    """Forward progress at follow step 8: every arm, the slope and the share accounted for (b_turn.csv, the turn toward
    where a rotated trace points at steps 2-16, read by no figure or claim since b_rotation.csv, dropped 14 Oct)."""
    name, d = one_run(paths)
    out = pd.DataFrame(pf.summarise(d, sorted(set(steps) | {STEP}), rng, name))
    keep = ((out.metric == "forward") & (out.step == STEP)) | (out.metric == "turn_toward_installed")
    return out[keep].assign(seed=seed, ckp=ckp)


def water_rows(paths, rng, seed, ckp, metrics=("drank",)):
    name, d = one_run(paths)
    out = pd.DataFrame(nec.summarise(d, [STEP], rng, name))
    return out[out.metric.isin(metrics)].assign(seed=seed, ckp=ckp)


def fade_event_rows(name, d, seed, score, metric, steps, rng):
    """Per need and follow step k, an event score per arm (mean over events), its slope on alpha and the blind and
    scramble arms against alpha = 0 (c_home_arrival, c_home_first_drink)."""
    rows = []
    for need, part in d.groupby("need"):
        arms, episodes = part.arm.to_numpy(), part.episode.to_numpy()
        alpha = np.array([nec.alpha_of(x) for x in arms])
        for k in steps:
            v = score(part, k)
            base = dict(seed=seed, need=need, step=k, metric=metric)
            for arm in sorted(set(arms)):
                m = arms == arm
                rows.append({**base, "arm": arm, "value": float(v[m].mean()), "ci_low": np.nan, "ci_high": np.nan,
                             "events": int(m.sum())})
            fit = nec.slope(v, alpha, episodes, rng)
            if fit is None:
                raise SystemExit(f"{name} {need}: no slope on alpha for {metric}")
            rows.append({**base, "arm": "slope on alpha", "value": fit[0], "ci_low": fit[1], "ci_high": fit[2],
                         "events": fit[3]})
            for other in nec.CONTRASTED:
                fit = nec.contrast(v, arms, episodes, other, "fade_000", rng)
                if fit is None:
                    raise SystemExit(f"{name} {need}: no {other} arm for {metric}")
                rows.append({**base, "arm": f"{other} - fade_000", "value": fit[0], "ci_low": fit[1],
                             "ci_high": fit[2], "events": fit[3]})
    return rows


# --- units: one analysis call on one run each, with its own generator (figdata_units, 22 Nov) ---------------------
def u_path(rng, paths, seed, ckp):
    return path_rows(paths, rng, seed, ckp)


def u_rot(rng, paths, seed, map_):
    name, dd = nec.pooled_runs(paths)[0]
    return rf.summarise(name, dd, STEP, 8)[0].assign(seed=seed, map=map_)


def u_home(rng, paths, seed):
    return water_rows(paths, rng, seed, 2000, HOME_METRICS)


def u_edit(rng, paths, seed, hold):
    return pe.release(pe.pooled(paths), rng, 2000).assign(seed=seed, hold=hold)


def u_arrival(rng, paths, seed):
    name, d = one_run(paths)
    return pd.DataFrame(fade_event_rows(name, d, seed, lambda p, k: nec.reached(p, k, "water"), "reached",
                                        ARRIVAL_STEPS, rng))


def u_first(rng, paths, seed):
    name, d = one_run(paths)
    if not (np.allclose(d.own_dr, d.home_dr) and np.allclose(d.own_dc, d.home_dc)):
        raise SystemExit(f"{name}: the faded offset is not the main water's")
    return pd.DataFrame(fade_event_rows(name, d, seed, pr.first_drink_at_home, "drank_at_home", FIRST_DRINK_STEPS, rng))


def plan(R):
    """The units of every output, by group, in the order the outputs concatenate them."""
    rel = lambda pattern: os.path.relpath(pattern, R)
    def unit(kind, fn, patterns, at_least, **kw):
        """patterns: one glob, or a list of (glob, fewest files) for a run read from several folders."""
        pairs = [(patterns[0], at_least)] if len(patterns) == 1 else patterns
        return Unit((kind,) + tuple(rel(p) for p, _ in pairs), fn,
                    paths=[f for p, n in pairs for f in files(p, n)], **kw)
    pfd = os.path.join(item(R, "main", "act2", "m2_path_fade"), "trained2000_fa99519")
    ed = os.path.join(item(R, "main", "act2", "m2_position_edit"), "trained2000_fa99519")
    use = item(R, "main", "act2", "m2_use_training")
    # the main-water fade on trips (27 Nov; II.2.i): thirsty and hungry-and-fed, eight shards each, one folder
    ht = os.path.join(item(R, "main", "act2", "m2_home_fade_trip"), "home_fade_trip_367a041")
    u1000 = os.path.join(item(R, "main", "act2", "m2_use_1000"), "update1000_fades_9fd6905")
    chk = os.path.join(item(R, "appendix", "act2", "a_act2_checks"), "trained2000_fa99519")
    nb = os.path.join(item(R, "main", "act2", "m2_path_fade_maps"), "neighbours_use_a778386")
    um = os.path.join(item(R, "main", "act2", "m2_use_training_maps"), "use_training_maps_cf25f6a")
    fill = os.path.join(R, "main", "act2", "m2_use_training_maps", "raw", "fill_500_750_1e21be6", "path_fade")
    if not os.path.isdir(fill):
        raise SystemExit(f"{fill} missing: collect m2_use_training_maps first (collect_paper_results.py)")
    B = "mt2_s64_structds_tiles0064_s{s}"
    G = {k: [] for k in ("B_path", "B_rot", "home", "edit", "train_path", "nb_path",
                         "nb_rot", "early", "fill", "arrival", "first")}
    for s in range(1, 6):
        run = B.format(s=s)
        pat = os.path.join(pfd, f"{run}_002000_path_fade_shard*.csv")
        G["B_path"].append(unit("path", u_path, [pat], 4, seed=s, ckp=2000))
        G["B_rot"].append(unit("rotation", u_rot, [pat], 4, seed=s, map_="B"))
        for need in ("thirsty", "hungry_fed"):
            p = os.path.join(ht, f"{run}_002000_home_fade_{need}_shard*.csv")
            G["home"].append(unit("home", u_home, [p], 8, seed=s))
            G["arrival"].append(unit("arrival", u_arrival, [p], 8, seed=s))
            G["first"].append(unit("first drink", u_first, [p], 8, seed=s))
        for hold, p in (("released", f"{run}_002000_position_hold0*.csv"),
                        ("held", f"{run}_002000_position_hold16_shard*.csv")):
            G["edit"].append(unit("position edit", u_edit, [os.path.join(ed, p)], 1, seed=s, hold=hold))
    # B's path fade at 200, 400 and 1,000 enters only d_maps_training, which shows seeds 1-3 (MAP_SEEDS); seeds 4-5 were
    # run too but enter no reported result since the phase table was cut (06d622f), so they are not read (30 Nov 2026)
    for ckp in (200, 400, 1000):
        c6 = f"{ckp:06d}"
        for s in MAP_SEEDS:
            run = B.format(s=s)
            if ckp == 1000:
                src = u1000
            elif s == 1:
                src = os.path.join(use, "peak_B200_3bb7060" if ckp == 200 else "peak_body_509ef6e")
            else:
                src = os.path.join(use, "trainlen_use_f833075")
            G["train_path"].append(unit("path", u_path, [os.path.join(src, f"{run}_{c6}_path_fade_shard*.csv")], 4,
                                        seed=s, ckp=ckp))
    # f: between maps - the path fade on the neighbours at 2,000, five seeds each (seed 1 of s45 and u64 from the
    # 5 October round, a_act2_checks; the rest from neighbours_use_a778386), read as the B seeds are
    for label, base in (("s45", "structds_tiles0045"), ("u64", "unstr_tiles0064"), ("u45", "unstr_tiles0045")):
        for s in range(1, 6):
            src = chk if (s == 1 and label != "u45") else nb
            pat = os.path.join(src, f"mt2_s64_{base}_s{s}_002000_path_fade_shard*.csv")
            G["nb_path"].append((label, unit("path", u_path, [pat], 4, seed=s, ckp=2000)))
            G["nb_rot"].append(unit("rotation", u_rot, [pat], 4, seed=s, map_=label))
    # d_maps_training: the path fade over training on the four maps of Fig. 2d, seeds 1-3 - use_training_maps_cf25f6a
    # (structured 64 at 25-100, the neighbours at 25-1,000), and updates 500 and 750 from fill_500_750_1e21be6 (21 Nov)
    for label, base in (("B", "structds_tiles0064"), ("s45", "structds_tiles0045"), ("u64", "unstr_tiles0064"),
                        ("u45", "unstr_tiles0045")):
        for ckp in MAP_CKPS if label != "B" else [k for k in MAP_CKPS if k < 200]:
            for s in MAP_SEEDS:
                pat = os.path.join(um, f"mt2_s64_{base}_s{s}_{ckp:06d}_path_fade_shard*.csv")
                G["early"].append((label, unit("path", u_path, [pat], 4, seed=s, ckp=ckp)))
        for ckp in FILL_CKPS:
            for s in MAP_SEEDS:
                pat = os.path.join(fill, f"mt2_s64_{base}_s{s}_{ckp:06d}_path_fade_shard*.csv")
                G["fill"].append((label, unit("path", u_path, [pat], 4, seed=s, ckp=ckp)))
    return G


def outputs(R):
    G = plan(R)
    units = lambda *groups: [u[1] if isinstance(u, tuple) else u for g in groups for u in G[g]]
    get = lambda r, g: [r[u.key] for u in G[g]]
    labelled = lambda r, g: [r[u.key].assign(map=label) for label, u in G[g]]

    def b_all(r):   # B at 2,000 (f_maps), and forward only (b_path)
        return pd.concat(get(r, "B_path"))

    def training(r):   # B's path fade at 200, 400, 1,000 and 2,000 (d_maps_training)
        b = b_all(r)
        return pd.concat(get(r, "train_path") + [b[b.metric == "forward"]])

    def f_maps(r):
        maps = labelled(r, "nb_path")
        f = pd.concat(maps + [b_all(r).assign(map="B")])
        return f[f.step == STEP]

    def d_maps_training(r):
        early = labelled(r, "early")
        f = f_maps(r)
        late = pd.concat([training(r).assign(map="B"), f[f["map"] != "B"]])
        dm = pd.concat(early + [late[late.seed.isin(MAP_SEEDS)]])
        dm = dm[(dm.metric == "forward") & (dm.step == STEP)]
        mid = pd.concat(labelled(r, "fill"))
        dm = pd.concat([dm, mid[(mid.metric == "forward") & (mid.step == STEP)]])
        if (dm.groupby(["map", "ckp"]).seed.nunique() != len(MAP_SEEDS)).any() or \
                dm.ckp.nunique() != len(MAP_CKPS) + len(FILL_CKPS) + 1:
            raise SystemExit("d_maps_training: every map needs seeds 1-3 at updates 25-2,000")
        return dm

    def by_need(name, frames):
        out = pd.concat(frames)
        if (out.groupby("need").seed.nunique() != 5).any() or out.need.nunique() != 3:
            raise SystemExit(f"{name}: expected five seeds for each of thirsty, hungry and fed")
        return out

    def b_path(r):
        b = b_all(r)
        return b[b.metric == "forward"]

    return {
        "b_path": (units("B_path"), b_path),
        "b_rotation": (units("B_rot", "nb_rot"), lambda r: pd.concat(get(r, "B_rot") + get(r, "nb_rot"))),
        "c_home": (units("home"), lambda r: pd.concat(get(r, "home"))),
        "c_home_arrival": (units("arrival"), lambda r: by_need("c_home_arrival", get(r, "arrival"))),
        "c_home_first_drink": (units("first"), lambda r: by_need("c_home_first_drink", get(r, "first"))),
        "d_edit": (units("edit"), lambda r: pd.concat(get(r, "edit"))),
        "d_maps_training": (units("early", "train_path", "B_path", "nb_path", "fill"),
                            d_maps_training),
        "f_maps": (units("nb_path", "B_path"), f_maps),
    }


def main(argv=None):
    args = parse_args(__doc__, argv)
    build(outputs(args.results), args)


if __name__ == "__main__":
    main()
