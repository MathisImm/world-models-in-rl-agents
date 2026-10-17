"""The numbers the text reports that no figure or supplement table holds, as CSVs (paper_results/textdata/).

    textdata.py --results <Paper/paper_results>

Every reported number must have a CSV behind it (13 October 2026); figdata_act*.py cover the figures and the
supplement's generators its tables. This writes the rest, from the collected items through the analysis scripts' own
functions:

  gates.csv          gate attribution on the five B seeds at 2,000: per run, body value and route, the change of each
                     gate in units of its own spread (gate_summary.parse; m3_gates)
  body_c.csv         thirst written into c of fed agents (held ladder, five seeds at 2,000): drinking and eating in the
                     window and the heading at 8 steps, per arm and the contrasts against sigma 0 (body_causality.summarise;
                     a_act3_body; to be replaced by the per-step rerun body_c_consumption_c7e7bf2 when it lands)
  body_c_steps.csv   the c-write rerun with per-step consumption (body_c_consumption_c7e7bf2; m3_body_c_consumption):
                     drinking and eating within 4, 8 and 16 steps per arm, and the largest dose and the blind write
                     against sigma 0, per seed (body_causality.summarise within; 14 Oct)
  satiety_maps.csv   satiety 4 steps before the turn on structured 64, structured 45, unstructured 64 and (14 Oct)
                     unstructured 45 (m3_prereturn_u45), five seeds:
                     drinking and eating in the 24 followed steps, patched minus unpatched (patch_destination.table;
                     m3_prereturn, m3_prereturn_designA, a_act3_checks)
  width_mlp.csv      the width twins (256 units) against their 64-unit partners, read by the perceptron: gain per target,
                     age and pair (width_pairs.paired, probe_summary.gains model mlp; a8_width_horizon)
  specificity.csv    resource specificity on B at 2,000: the share of predictions nearer the probe's own resource where
                     water and foliage lie in opposite directions, the state against its shuffled control, beyond 8, 16
                     and 32 views (probe_summary.specificity; m1_memory_B)
  original.csv       trip outcomes on Original Easy and Hard at 2,000 (behaviour_curve.load; a7_environment, a5_returns)
  placebo_moved.csv  position edit: how far agents get from their start (moved_k, tiles) per arm, released and held, five
                     seeds (position_edit.direction_free; m2_position_edit)
  onset.csv          the onset runs: gain and errors of every target per update and replicate (onset_curve.curve;
                     m1_training), the data behind the onset order - its rule is still to be decided
Missing items stop the script (2026-10-13).
"""
import argparse
import glob
import importlib.util
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DRAWS = 2000


def _module(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def raw(results, section, place, item, *rest):
    path = os.path.join(results, section, place, item, "raw", *rest)
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: collect {item} first")
    return path


def files(pattern, n=None):
    found = sorted(glob.glob(pattern))
    if not found or (n is not None and len(found) != n):
        raise SystemExit(f"expected {n or 'some'} files for {pattern}, found {len(found)}")
    return found


def gates(r):
    gs = _module("gate_summary")
    rows = []
    for f in files(os.path.join(raw(r, "main", "act3", "m3_gates", "gates_B2000_1a9cd93"), "*.txt"), 5):
        _, routes, band = gs.parse(f)
        rows += [dict(x, chance_mean=band[0], chance_lo=band[1], chance_hi=band[2]) for x in routes]
    return pd.DataFrame(rows)


def body_c(r):
    bc, nec = _module("body_causality"), _module("necessity")
    rng = np.random.default_rng(0)
    paths = [os.path.join(raw(r, "appendix", "act3", "a_act3_body", "interventions", "body_held_858ae4e"),
                          "mt2_s64_structds_tiles0064_s1_002000_body_c_thirst.csv")]
    paths += files(os.path.join(raw(r, "appendix", "act3", "a_act3_body", "interventions", "body_c_seeds_268133b"),
                                "mt2_s64_structds_tiles0064_s?_002000_body_c_thirst.csv"), 4)
    out = []
    for s, p in enumerate(paths, 1):
        d = nec.shadow_drift(pd.read_csv(p), None, p)
        out.append(pd.DataFrame(bc.summarise(d, [8], rng, p)).assign(seed=s))
    return pd.concat(out, ignore_index=True)


SATIETY_MEASURES = ["drank", "ate", "closer_home", "outward"]   # closer_home and outward since 15 Oct (filtered after
                                                                # the draws, so the drinking rows keep their numbers)


def satiety_maps(r):
    pr, pdst = _module("prereturn"), _module("patch_destination")
    rng = np.random.default_rng(0)
    b = raw(r, "main", "act3", "m3_prereturn", "interventions", "trained2000_fa99519")
    core = raw(r, "main", "act3", "m3_prereturn_designA", "interventions", "prereturn_core_c302344")
    nb = raw(r, "appendix", "act3", "a_act3_checks", "interventions", "prereturn_neighbours_56669d5")
    rows = []
    for label, tag in (("B", "structds_tiles0064"), ("s45", "structds_tiles0045"), ("u64", "unstr_tiles0064")):
        for s in range(1, 6):
            src = b if label == "B" else (nb if s == 1 else core)
            first = files(os.path.join(src, f"mt2_s64_{tag}_s{s}_002000_water_satiety_lead4.csv"), 1)
            d = pr.pooled(first + sorted(glob.glob(first[0][:-4] + "_from*.csv")))
            t = pdst.table(d, "treated", [8, 16], rng, DRAWS)
            rows.append(t[t.measure.isin(SATIETY_MEASURES)].assign(map=label, seed=s))
    u45 = raw(r, "main", "act3", "m3_prereturn_u45", "interventions", "prereturn_u45_1075982")   # 14 Oct, drawn last
    for s in range(1, 6):
        first = files(os.path.join(u45, f"mt2_s64_unstr_tiles0045_s{s}_002000_water_satiety_lead4.csv"), 1)
        d = pr.pooled(first + sorted(glob.glob(first[0][:-4] + "_from*.csv")))
        t = pdst.table(d, "treated", [8, 16], rng, DRAWS)
        rows.append(t[t.measure.isin(SATIETY_MEASURES)].assign(map="u45", seed=s))
    return pd.concat(rows, ignore_index=True)


def body_c_steps(r):
    """The c-write rerun with per-step consumption (body_c_consumption_c7e7bf2, same collection seeds as body_c):
    drinking and eating within 4, 8 and 16 steps per arm and the largest dose and the blind write against sigma 0."""
    bc, nec = _module("body_causality"), _module("necessity")
    rng = np.random.default_rng(0)
    src = raw(r, "main", "act3", "m3_body_c_consumption", "interventions", "body_c_consumption_c7e7bf2")
    out = []
    for p in files(os.path.join(src, "mt2_s64_structds_tiles0064_s?_002000_body_c_thirst.csv"), 5):
        d = nec.shadow_drift(pd.read_csv(p), None, p)
        rows = pd.DataFrame(bc.summarise(d, [4, 8, 16], rng, p, within=True))
        keep = rows.metric.isin(["drank_within", "ate_within", "delivered level"])
        out.append(rows[keep].assign(seed=int(re.search(r"_s(\d)_002000_", p)[1])))
    return pd.concat(out, ignore_index=True)


def width_mlp(r):
    ps, wp = _module("probe_summary"), _module("width_pairs")
    root = raw(r, "appendix", "A8_width", "a8_width_horizon", "mlp_coord_width_fac4d8b")
    d = ps.load([root], "position")
    tw, pa = d[d.run.str.contains("_h256")], d[~d.run.str.contains("_h256")]
    m = wp.paired(ps.gains(tw, "position", "frame", model="mlp"), ps.gains(pa, "position", "frame", model="mlp"), "gain")
    return m[["k", "target", "age", "gain_256", "gain_64", "n_256", "n_64"]]


def specificity(r):
    ps = _module("probe_summary")
    d = ps.load([raw(r, "main", "act1", "m1_memory_B", "probe_round2000_fa99519")], "memory")
    out = []
    for b in ("buffer8", "buffer16", "buffer32"):
        s = ps.specificity(d, b)
        x = ps.BASELINES[b]
        p = s.pivot_table(index=["target", "run", "fixed_age"], columns="input", values="value").reset_index()
        p = p.rename(columns={f"c+{x}": "state", f"c_shuffled+{x}": "shuffled"})
        out.append(p.assign(baseline=b, difference=p.state - p.shuffled))
    return pd.concat(out, ignore_index=True)


def original(r):
    """Original Easy (a7_environment) and Original Hard (a5_returns) at 2,000."""
    bcv = _module("behaviour_curve")
    easy = files(os.path.join(raw(r, "appendix", "A7_environment", "a7_environment", "behaviour_easy2000_b0be0cb"),
                              "mt2_t1_orig_easy_h64_s?_002000_excursions.csv"))
    hard = files(os.path.join(raw(r, "appendix", "A5_returns", "a5_returns", "behaviour2000_fa99519"),
                              "mt2_t1_orig_hard_h64_s?_002000_excursions.csv"))
    d = bcv.load(easy + hard)
    return d[["map", "seed", "ckp", "metric", "value", "ci_low", "ci_high", "n", "n_lives"]]


def placebo_moved(r):
    pe = _module("position_edit")
    rng = np.random.default_rng(0)
    ed = raw(r, "main", "act2", "m2_position_edit", "interventions", "trained2000_fa99519")
    rows = []
    for s in range(1, 6):
        run = f"mt2_s64_structds_tiles0064_s{s}"
        for hold, pat in (("released", f"{run}_002000_position_hold0*.csv"), ("held", f"{run}_002000_position_hold16_shard*.csv")):
            d = pe.pooled(files(os.path.join(ed, pat)))
            rows.append(pe.direction_free(d, rng, DRAWS).assign(seed=s, hold=hold))
    return pd.concat(rows, ignore_index=True)


def onset(r):
    oc = _module("onset_curve")
    return pd.concat([oc.curve(raw(r, "main", "act1", "m1_training", f"trainlen_early_s{s}_b4a4d9e"), "buffer8")
                      for s in (1, 2)], ignore_index=True)


TABLES = {"gates": gates, "body_c": body_c, "body_c_steps": body_c_steps, "satiety_maps": satiety_maps, "width_mlp": width_mlp,
          "specificity": specificity, "original": original, "placebo_moved": placebo_moved, "onset": onset}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--only", default=None, help="comma-separated table names (default: all)")
    args = ap.parse_args(argv)
    out = os.path.join(args.results, "textdata")
    os.makedirs(out, exist_ok=True)
    names = args.only.split(",") if args.only else list(TABLES)
    for name in names:
        if name not in TABLES:
            raise SystemExit(f"unknown table {name}; known: {', '.join(TABLES)}")
        t = TABLES[name](args.results)
        t.to_csv(os.path.join(out, f"{name}.csv"), index=False)
        print(f"{name}.csv: {len(t)} rows", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
