"""LaTeX tables of the mt2 runs for the paper's supplement, read from the configs.

    python scripts/mt2/paper_tables.py --reached reached.csv --out-dir <paper>/tables

reached.csv holds "run,update" (the update each run reached, from its progress.txt on the cluster); the configs give
everything else. Writes supp_runs.tex (every run of the paper with the updates its seeds reached), supp_env.tex
(environment parameters by map family) and supp_hp.tex (training hyperparameters). Raises on a run without a config
or without a reached update, and on a family whose runs disagree on a parameter the table prints once.
"""
import argparse
import csv
import pathlib
import re
from collections import defaultdict

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs" / "mt2"
# (family title, regex on the run name without its seed, config set)
FAMILIES = (
    ("Reference and density", r"mt2_s64_(structds|unstr)_tiles\d{4}", "sweep64"),
    ("Foliage regrowth", r"mt2_s64_(structds|unstr)_regrow\d{4}", "sweep64"),
    ("Width (256 units)", r"mt2_s64_(structds|unstr)_(tiles|regrow)\d{4}_h256", "sweep64"),
    ("Memoryless control", r"mt2_s64_structds_tiles0064_nomem", "sweep64"),
    ("Onset (first 50 updates)", r"mt2_s64_structds_tiles0064_early", "sweep64"),
    ("Original maps", r"mt2_t1_orig_(hard|easy)_h64", "table1"),
    ("Pilots", r"pilot_m(64|96)_(struct_tiles0063|unstr_tiles0063|struct_tiles0150|unstr_tiles0150|unstr_tiles0024|sbig_long"
               r"|struct_bptt16|struct_h512bptt32)", "pilot"),
)
GENERATORS = {"structured_dense_shuffled": "structured", "structured_new": "structured", "unstructured": "unstructured",
              "original": "original"}
ENV_KEYS = (("map_size", "Map size"), ("num_agents", "Agents"), ("max_episode_length", "Episode length (steps)"),
            ("resource_depletion_rate", "Food and water depletion per step"),
            ("resource_starvation_rate", "HP loss per step at zero food"),
            ("resource_dehydration_rate", "HP loss per step at zero water"),
            ("resource_harvest_restore_fraction", "Restored per harvest (fraction of 100)"),
            ("resource_health_restore_fraction", "HP recovery per step (fraction of 100)"),
            ("resource_health_regen_threshold", "Recovery while food and water exceed (fraction)"),
            ("resource_foliage_respawn", "Foliage regrowth probability per step"),
            ("player_vision_radius", "Vision radius (tiles)"), ("combat_melee_reach", "Combat reach (tiles)"),
            ("spawn_immunity", "Spawn immunity (steps)"), ("health_weight", "Reward weight on HP change"))
HP_KEYS = (("learning_rate", "Learning rate (Adam, $\\epsilon = 10^{-5}$), annealed"), ("gamma", "Discount $\\gamma$"),
           ("gae_lambda", "GAE $\\lambda$"), ("clip_coef", "Clipping $\\epsilon$"), ("vf_clip_coef", "Value clipping"),
           ("ent_coef", "Entropy coefficient"), ("vf_coef", "Value-loss coefficient"),
           ("max_grad_norm", "Gradient-norm clip"), ("update_epochs", "Epochs per update"),
           ("batch_size", "Agent steps per update"), ("batch_rows", "Rows per minibatch"),
           ("bptt_horizon", "BPTT horizon (steps)"), ("num_envs", "Parallel environments"),
           ("stop_update", "Updates (seed 1)"), ("checkpoint_interval", "Checkpoint every (updates)"))


def load(path):
    cfg = yaml.safe_load(open(path))["basic"]
    return cfg


def num(v):
    if isinstance(v, str):  # PyYAML reads exponents without a dot in the mantissa sign ("1.5e-4") as strings
        try:
            v = float(v)
        except ValueError:
            return v
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, int) or (isinstance(v, float) and v.is_integer()):
        return f"{int(v):,}".replace(",", "{,}")
    if abs(v) < 1e-3:
        mant, exp = f"{v:.1e}".split("e")
        return f"${float(mant):g}\\times 10^{{{int(exp)}}}$"
    return f"{v:g}"


def seeds_cell(seeds):
    """{seed: update} -> "1: 5{,}000; 2--5: 2{,}000" (consecutive seeds with the same update merged)."""
    out, run = [], []
    for s in sorted(seeds):
        if run and s == run[-1] + 1 and seeds[s] == seeds[run[0]]:
            run.append(s)
        else:
            if run:
                out.append(run)
            run = [s]
    out.append(run)
    label = lambda r: str(r[0]) if len(r) == 1 else f"{r[0]}--{r[-1]}"
    return "; ".join(f"{label(r)}: {num(seeds[r[0]])}" for r in out)


# collection roots on the cluster -> what the paper calls them; roots not listed here raise
COLLECTION_ROOTS = (
    (r"sweep64", "Sweep, seed 1"), (r"hist32_sweep", "Neighbours and unstructured 23 (read-outs, interventions)"),
    (r"std_.*", "Neighbours at the collection standard"), (r"hist32", "Regrowth ladder, Structured Big and others"),
    (r"arch_.*", "Width twins and architecture pilots"), (r"bptt_.*", "Training horizon (BPTT 8 against 16)"),
    (r"seeds2000_.*", "Five seeds of B"), (r"peak_B_.*", "B near the memory peak"),
    (r"trainlen_early_.*", "Onset (first 50 updates)"), (r"trainlen_.*", "Training length"))


def write_collections(path, target):
    groups = defaultdict(lambda: {"runs": set(), "updates": set()})
    for row in csv.reader(open(path)):
        if len(row) != 6:
            continue  # directory listings mixed into the dump
        root, run, update, episodes, history, ages = row
        label = next((lab for pat, lab in COLLECTION_ROOTS if re.fullmatch(pat, root)), None)
        if label is None:
            raise SystemExit(f"collection root {root!r} has no label in COLLECTION_ROOTS")
        g = groups[(label, int(episodes), int(history), ages)]
        g["runs"].add(run); g["updates"].add(int(update))
    with open(target, "w") as fh:
        fh.write("% generated by rl-mt-repro scripts/mt2/paper_tables.py; do not edit by hand\n")
        fh.write("\\begin{longtable}{p{4.2cm}rrrp{3.4cm}r}\n\\caption{\\textbf{Recorded collections.} Episodes per "
                 "run and update; history is the number of stored observations per record (the current one "
                 "included).}\\label{tab:supp_collections}\\\\\n\\toprule\n")
        head = "Collection & Runs & Episodes & History & Fixed ages & Updates \\\\\n\\midrule\n"
        fh.write(head + "\\endfirsthead\n\\toprule\n" + head + "\\endhead\n")
        order = [lab for _, lab in COLLECTION_ROOTS]
        for (label, episodes, history, ages), g in sorted(groups.items(), key=lambda kv: (order.index(kv[0][0]), kv[0][1:])):
            ups = sorted(g["updates"])
            upd = num(ups[0]) if len(ups) == 1 else f"{len(ups)} ({num(ups[0])}--{num(ups[-1])})"
            fh.write(f"{label} & {len(g['runs'])} & {num(episodes)} & {history} & {ages.replace('-', ', ')} & {upd} \\\\\n")
        fh.write("\\bottomrule\n\\end{longtable}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reached", required=True, help="CSV run,update from the cluster's progress files")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--collections", default=None,
                    help="CSV root,run,update,episodes,history,ages-joined-by-dashes from the collection meta files; "
                         "writes supp_collections.tex")
    args = ap.parse_args(argv)
    reached = {r[0]: int(r[1]) for r in csv.reader(open(args.reached)) if r and r[1].strip()}
    out = pathlib.Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    rows, family_cfg, run_cfgs = [], {}, {}
    for title, pattern, cset in FAMILIES:
        groups = defaultdict(dict)
        for run, update in reached.items():
            m = re.fullmatch(rf"({pattern})_s(\d)", run)
            if m:
                groups[m.group(1)][int(m.group(m.lastindex))] = update
        if not groups:
            raise SystemExit(f"no reached runs for family {title!r}")
        for base in sorted(groups):
            path = CONFIGS / cset / f"{base}_s1.yaml"
            if not path.exists():
                raise SystemExit(f"{path} missing")
            cfg = load(path)
            env, train, rec = cfg["env"], cfg["train"], cfg["recurrent"]
            gen = env.get("new_generator") or "original"
            if gen not in GENERATORS:
                raise SystemExit(f"{base}: unknown generator {gen!r}")
            tiles = "--" if GENERATORS[gen] == "original" else num(env["tiles"])
            rows.append((title, base.replace("_", "\\_"), GENERATORS[gen], num(env["map_size"]), num(env["num_agents"]),
                         tiles, num(env["resource_foliage_respawn"]), num(rec["hidden_size"]),
                         num(train["bptt_horizon"]), seeds_cell(groups[base])))
            family_cfg.setdefault(title, cfg)
            run_cfgs[base] = cfg

    with open(out / "supp_runs.tex", "w") as fh:
        fh.write("% generated by rl-mt-repro scripts/mt2/paper_tables.py; do not edit by hand\n")
        fh.write("\\begin{longtable}{p{4.6cm}lrrrrrrp{2.9cm}}\n")
        fh.write("\\caption{\\textbf{Training runs.} Map is the map size in tiles; the playing area is its central "
                 "$(\\text{map}/2+1)^2$ tiles ($33\\times33$ at 64), enclosed by a void border. Tiles are resource "
                 "tiles (water and foliage, half each); seeds list the update each reached.}\\label{tab:supp_runs}\\\\\n\\toprule\n")
        head = "Run & Generator & Map & Agents & Tiles & Regrowth & Units & BPTT & Seeds: update \\\\\n\\midrule\n"
        fh.write(head + "\\endfirsthead\n\\toprule\n" + head + "\\endhead\n")
        current = None
        for r in rows:
            if r[0] != current:
                current = r[0]
                fh.write(f"\\multicolumn{{9}}{{l}}{{\\textit{{{current}}}}}\\\\\n")
            fh.write(" & ".join(r[1:]) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{longtable}\n")

    # columns: the runs each column stands for; a value is printed once only if all of them agree, and the
    # parameters that Table supp_runs lists per run are printed as "per run" where they differ
    columns = (("B and sweep", r"mt2_s64_.*"), ("Original Hard", r"mt2_t1_orig_hard_h64"),
               ("Original Easy", r"mt2_t1_orig_easy_h64"), ("Pilots", r"pilot_(?!m96_sbig).*"),
               ("Structured Big", r"pilot_m96_sbig_long"))
    per_run = {"map_size", "num_agents", "resource_foliage_respawn"}
    with open(out / "supp_env.tex", "w") as fh:
        fh.write("% generated by rl-mt-repro scripts/mt2/paper_tables.py; do not edit by hand\n")
        fh.write("\\begin{table}[ht]\\centering\n\\caption{\\textbf{Environment parameters} by map family; "
                 "\\emph{per run} refers to Table~\\ref{tab:supp_runs}.}\\label{tab:supp_env}\n\\small\n"
                 "\\resizebox{\\linewidth}{!}{\\begin{tabular}{l" + "r" * len(columns) + "}\n\\toprule\n")
        fh.write("Parameter & " + " & ".join(c[0] for c in columns) + " \\\\\n\\midrule\n")
        for key, label in ENV_KEYS:
            section = "reward_wrapper" if key == "health_weight" else "env"
            vals = []
            for name, pattern in columns:
                cfgs = [c for b, c in run_cfgs.items() if re.fullmatch(pattern, b)]
                if not cfgs:
                    raise SystemExit(f"column {name}: no runs")
                values = {c[section][key] for c in cfgs if key in c[section]}
                if len(values) != 1 or any(key not in c[section] for c in cfgs):
                    if key in per_run:
                        vals.append("per run"); continue
                    raise SystemExit(f"column {name}: runs disagree on {key}: {sorted(map(str, values))}")
                vals.append(num(values.pop()))
            fh.write(f"{label} & " + " & ".join(vals) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}}\n\\end{table}\n")

    train = family_cfg["Reference and density"]["train"]
    with open(out / "supp_hp.tex", "w") as fh:
        fh.write("% generated by rl-mt-repro scripts/mt2/paper_tables.py; do not edit by hand\n")
        fh.write("\\begin{table}[ht]\\centering\n\\caption{\\textbf{Training hyperparameters} (PPO, all runs unless "
                 "Table~\\ref{tab:supp_runs} states otherwise).}\\label{tab:supp_hp}\n\\small\n"
                 "\\begin{tabular}{lr}\n\\toprule\n")
        for key, label in HP_KEYS:
            if key not in train:
                raise SystemExit(f"{key} missing from the training config")
            fh.write(f"{label} & {num(train[key])} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    if args.collections:
        write_collections(args.collections, out / "supp_collections.tex")
    print(f"{len(rows)} runs in {len(FAMILIES)} families -> {out}")


if __name__ == "__main__":
    main()
