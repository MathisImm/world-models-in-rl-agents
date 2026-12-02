"""LaTeX tables of the mt2 runs for the paper's supplement, read from the configs.

    python scripts/mt2/paper_tables.py --reached reached.csv --out-dir <paper>/tables
        [--collections collections_list.csv --sources collection_sources.csv]

reached.csv holds "run,update" (the update each run reached, from its progress.txt on the cluster); the configs give
everything else. Writes supp_runs.tex (every run of the paper with the updates its seeds reached), supp_env.tex
(environment parameters by map family) and supp_hp.tex (training hyperparameters). Raises on a run without a config
or without a reached update, and on a family whose runs disagree on a parameter the table prints once.
"""
import argparse
import csv
import pathlib
import math
import re
from collections import defaultdict

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs" / "mt2"
# the 256-unit twins the width result analyses (the three pairs whose two networks have equal test pools); the other
# twins trained (unstructured 16 and the regrowth maps') enter no reported result and are not listed
WIDTH_TWINS = r"(structds_tiles0016|structds_tiles0064|unstr_tiles0256)"
# the pilots the supplement reports (width and training horizon on the map-96 pilot map); development pilots are not listed
PILOTS = r"pilot_m96_struct_(tiles0150|bptt16|h512bptt32)"
# (family title, regex on the run name without its seed, config set)
# runs a reported result opens but leaves out: the width claims read every 256-unit twin and its partner and keep the
# pairs with equal test pools (claims.py, _width_equal), which drops these
FILTERED = r"mt2_s64_(structds_regrow\d{4}|unstr_regrow\d{4})(_h256)?|mt2_s64_unstr_tiles0016_h256"
# update 0 (untrained) is in the survival and training-refit files of every run followed through training, but only the
# behaviour along training reports it (Table supp_behaviour_training and its claims: structured 64, seeds 1-3); the
# figures over training draw from update 25 (figS_act1.py, ckp > 0). Update 0 is listed for these runs only.
UPDATE0_REPORTED = r"mt2_s64_structds_tiles0064_s[123]"
STUDY_MAPS = r"mt2_s64_(structds|unstr)_tiles00(64|45)"
FAMILIES = (
    ("Study maps", STUDY_MAPS, "sweep64"),
    ("Density sweep", r"mt2_s64_(structds|unstr)_tiles(?!0064|0045)\d{4}", "sweep64"),
    ("Width (256 units)", rf"mt2_s64_{WIDTH_TWINS}_h256", "sweep64"),
    ("Memoryless control", r"mt2_s64_structds_tiles0064_nomem", "sweep64"),
    ("Original maps", r"mt2_t1_orig_(hard|easy)_h64", "table1"),
    ("Pilots (width and training horizon)", PILOTS, "pilot"),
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
HP_KEYS = (("gamma", "Discount $\\gamma$"),
           ("gae_lambda", "GAE $\\lambda$"), ("clip_coef", "Clipping $\\epsilon$"), ("vf_clip_coef", "Value clipping"),
           ("ent_coef", "Entropy coefficient"), ("vf_coef", "Value-loss coefficient"),
           ("max_grad_norm", "Gradient-norm clip"), ("update_epochs", "Epochs per update"),
           ("batch_size", "Agent steps per update"), ("batch_rows", "Minibatch (sequences of one BPTT horizon)"),
           ("bptt_horizon", "BPTT horizon (steps)"), ("num_envs", "Parallel environments"),
           ("checkpoint_interval", "Checkpoint every (updates)"))


# the learning rate decays linearly to 0 over total_timesteps // batch_size updates (clean_pufferl.py: lr * (1 - (update
# - 1) / total_updates)), far beyond the end of training; the table gives the rate at the checkpoints read
LR_AT = (2000, 5000)


def lr_cell(train):
    """'1.5 -> 1.43 (2,000) / 1.34 (5,000) x 10^-4': the start and the rate reached at LR_AT."""
    if train.get("anneal_lr") is not True:
        raise SystemExit("the learning-rate row assumes anneal_lr: True")
    lr, total = float(train["learning_rate"]), int(float(train["total_timesteps"])) // int(float(train["batch_size"]))
    if any(u > total for u in LR_AT):
        raise SystemExit(f"the decay ends at update {total}, before a checkpoint in {LR_AT}")
    exp = math.floor(math.log10(lr))
    at = " / ".join(f"{lr * (1 - (u - 1) / total) / 10 ** exp:.2f} ({num(u)})" for u in LR_AT)
    return f"{lr / 10 ** exp:g} $\\to$ {at} $\\times10^{{{exp}}}$"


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


# (collection root regex, run regex, what the collection serves); the first match wins, a collection matching none
# raises. Rows are written in this order, one per purpose.
COLLECTION_PURPOSES = (
    (r"(seeds2000|u45_2000|trained2000)_.*", r"mt2_s64_.*", "Main results"),
    (r"(trained2000|easy2000)_.*", r"mt2_t1_orig_(easy|hard)_h64_s\d", "Original maps (check)"),
    (r"nomem2000_.*", r".*_nomem_s\d", "Memoryless control"),
    (r"nomem256_.*", r".*_nomem_s\d", "Memoryless control, age 256 only"),
    (r"trainlen_(B|s45|u45|u64)(_s\d)?_.*", r"mt2_s64_.*", "Over training"),
    (r"trainlen_early_.*", r".*_early_s\d", "Onset (retrained)"),
    (r"(trainlen_use|peak_B200|peak_B|update1000)_.*", r"mt2_s64_structds_tiles0064_s\d",
     "Interventions at 200, 400, 1{,}000"),
    (r"(sweep64|hist32_sweep|hist32|std_.*)", r"mt2_s64_(structds|unstr)_tiles\d{4}_s1", "Density sweep"),
    (r"plateau_.*", r"mt2_s64_structds_tiles0016_s\d", "Structured 16"),
    (r"hist32", r"mt2_s64_.*_regrow\d{4}_s\d", None),   # the regrowth maps: recorded, behind no reported result
    (r"arch_.*", rf"mt2_s64_{WIDTH_TWINS}_h256_s\d", "Width (256 units)"),
    (r"arch_.*", r"mt2_s64_(unstr_tiles0016|(structds|unstr)_regrow\d{4})_h256_s\d", None),  # recorded, not in the width result
    (r"(arch|bptt)_.*", r"pilot_m96_struct_(bptt16|h512bptt32|tiles0150)_s1", "Pilots (width and training horizon)"),
    # development pilots, behind no reported result: recorded, not listed
    (r"(hist32|hist32_pilots|probe_pilots|arch_.*|trainlen_sbig_.*)", r"pilot_.*", None),
)
PILOT_NAMES = {"pilot_m96_struct_tiles0150": "BPTT 8", "pilot_m96_struct_bptt16": "BPTT 16",
               "pilot_m96_struct_h512bptt32": "512 units, BPTT 32"}


def collection_purpose(root, run):
    for root_re, run_re, label in COLLECTION_PURPOSES:
        if re.fullmatch(root_re, root) and re.fullmatch(run_re, run):
            return label
    raise SystemExit(f"collection {root}/{run} has no purpose in COLLECTION_PURPOSES")


def _seeds(seeds):
    s = sorted(seeds)
    if len(s) == 1:
        return f"seed {s[0]}"
    if s == list(range(s[0], s[-1] + 1)):
        return f"seeds {s[0]}--{s[-1]}"
    return "seeds " + ", ".join(map(str, s))


def _network(base):
    """(kind, label) of a run name without its seed; kind groups labels that are written as one range."""
    m = re.fullmatch(r"mt2_s64_(structds|unstr)_tiles(\d{4})", base)
    if m:
        return ("s" if m.group(1) == "structds" else "u", int(m.group(2)))
    if re.fullmatch(r"mt2_s64_.*_h256", base):
        return ("twin", base)
    if base == "mt2_s64_structds_tiles0064_nomem":
        return ("label", "s64 memoryless")
    if base == "mt2_s64_structds_tiles0064_early":
        return ("label", "s64")
    m = re.fullmatch(r"mt2_t1_orig_(easy|hard)_h64", base)
    if m:
        return ("label", f"Original {m.group(1).capitalize()}")
    if base in PILOT_NAMES:
        return ("pilot", PILOT_NAMES[base])
    raise SystemExit(f"{base}: no description for this run")


# the resource-tile densities of the sweep, per generator, in order: a run of them is written as a range
SWEEP_TILES = {"s": (16, 23, 32, 45, 64), "u": (23, 32, 45, 64, 128, 256)}


def describe_networks(runs):
    """Map types with their seeds, e.g. "s64, s45, u64, u45; seeds 1--5"; ranges for long density lists."""
    by_base = defaultdict(set)
    for run in runs:
        m = re.fullmatch(r"(.*)_s(\d)", run)
        if not m:
            raise SystemExit(f"{run}: no seed suffix")
        by_base[m.group(1)].add(int(m.group(2)))
    by_seeds = defaultdict(list)          # seed set -> networks
    for base, seeds in by_base.items():
        by_seeds[tuple(sorted(seeds))].append(_network(base))
    parts = []
    for seeds, nets in sorted(by_seeds.items(), key=lambda kv: (-len(kv[0]), kv[0])):
        kinds = defaultdict(list)
        for kind, label in nets:
            kinds[kind].append(label)
        names = []
        for gen, long in (("s", "structured"), ("u", "unstructured")):
            tiles = sorted(kinds.pop(gen, []), reverse=True)
            if any(t not in SWEEP_TILES[gen] for t in tiles):
                raise SystemExit(f"{gen}{sorted(set(tiles) - set(SWEEP_TILES[gen]))}: not a density of the sweep")
            at = sorted(SWEEP_TILES[gen].index(t) for t in tiles)
            if len(tiles) >= 3 and at == list(range(at[0], at[-1] + 1)):   # a range only without gaps
                names.append(f"{long} {tiles[-1]}--{tiles[0]}")
            else:
                names += [f"{gen}{t}" for t in tiles]
        if "twin" in kinds:
            names.append(f"256-unit twins of {len(kinds.pop('twin'))} sweep maps")
        if "pilot" in kinds:
            names.append("pilot (structured, map 96, 150 tiles): " + ", ".join(sorted(kinds.pop("pilot"))))
        names += sorted(kinds.pop("label", []))
        if kinds:
            raise SystemExit(f"undescribed networks: {kinds}")
        parts.append(f"{', '.join(names)}; {_seeds(seeds)}")
    return "; ".join(parts) if len(parts) == 1 else " / ".join(parts)


# fixed ages the reported analyses use; collections also hold records at 24, 31, 512 and 1,024 from earlier designs,
# used by no reported result and left out of the table
USED_AGES = (8, 16, 32, 64, 128, 256)


def format_ages(ages):
    """Fixed ages as "8--256" when they are the powers of two between two ends, with other ages appended; else a list."""
    ages = sorted(set(ages))
    powers = [a for a in ages if a & (a - 1) == 0]
    other = [a for a in ages if a & (a - 1)]
    chain = len(powers) >= 3 and all(b == 2 * a for a, b in zip(powers, powers[1:]))
    if not chain:
        return ", ".join(num(a) for a in ages)
    return ", ".join([f"{num(powers[0])}--{num(powers[-1])}"] + [num(a) for a in other])


def read_sources(path):
    """(root, run, update) of every collection behind a reported result (collection_sources.py)."""
    rows = list(csv.DictReader(open(path)))
    if not rows or not {"root", "run", "update"} <= set(rows[0]):
        raise SystemExit(f"{path}: expected columns root, run, update (collection_sources.py)")
    return {(r["root"], r["run"], int(r["update"])) for r in rows}


def write_collections(path, target, sources):
    """One row per group of networks recorded alike (purpose, episodes, stored observations, fixed ages, updates),
    for the collections behind a reported result (sources) only; update 0 only for UPDATE0_REPORTED."""
    per_run = defaultdict(set)            # (purpose, run, episodes, history, ages) -> updates
    listed = set()
    for row in csv.reader(open(path)):
        if len(row) != 6:
            raise SystemExit(f"{path}: expected 6 columns (root, run, update, episodes, history, ages), got {row}")
        root, run, update, episodes, history, ages = row
        purpose = collection_purpose(root, run)
        listed.add((root, run, int(update)))
        if (root, run, int(update)) not in sources or (int(update) == 0 and not re.fullmatch(UPDATE0_REPORTED, run)):
            continue
        if purpose is not None:
            ages = tuple(sorted(int(a) for a in ages.split("-") if int(a) in USED_AGES))
            if not ages:
                raise SystemExit(f"{root}/{run}: no fixed age the analyses use")
            per_run[(purpose, run, int(episodes), int(history), ages)].add(int(update))
    if sources - listed:
        raise SystemExit(f"{len(sources - listed)} collections behind a result are not in {path}: "
                         f"{sorted(sources - listed)[:3]}")
    rows = defaultdict(set)               # (purpose, episodes, history, ages, updates) -> runs
    for (purpose, run, episodes, history, ages), updates in per_run.items():
        rows[(purpose, episodes, history, ages, tuple(sorted(updates)))].add(run)
    with open(target, "w") as fh:
        fh.write("% generated by scripts/mt2/paper_tables.py; do not edit by hand\n")
        fh.write("\\setlength{\\tabcolsep}{4pt}\n\\begin{longtable}{p{2.3cm}p{3.5cm}p{1.8cm}rrp{1.9cm}}\n\\caption{\\textbf{Recorded collections}, "
                 "by what they serve; each row lists networks recorded alike. Networks: map types (s: structured, u: "
                 "unstructured, by resource tiles) with their seeds, every run in Table~\\ref{tab:supp_runs}. "
                 "Episodes are per network and update; an episode holds one life per agent (ten; twenty on Original "
                 "Hard). Each life gives a record at eight sampled ages and at every listed fixed age it reaches; a range of "
                 "fixed ages means its powers of two. Obs.: observations stored per record. The collections at 200, "
                 "400 and 1{,}000 serve the read-outs of the interventions; their fixed-age records are not analysed.}"
                 "\\label{tab:supp_collections}\\\\\n\\toprule\n")
        head = "Collection & Networks & Updates & Episodes & Obs. & Fixed ages \\\\\n\\midrule\n"
        fh.write(head + "\\endfirsthead\n\\toprule\n" + head + "\\endhead\n")
        for _, _, label in COLLECTION_PURPOSES:
            if label is None:
                continue
            mine = [(k[1:], runs) for k, runs in rows.items() if k[0] == label]
            mine.sort(key=lambda kv: (-len(kv[1]), -kv[0][0], -kv[0][1], kv[0][2], kv[0][3]))
            for n, ((episodes, history, ages, ups), runs) in enumerate(mine):
                upd = (", ".join(num(u) for u in ups) if len(ups) <= 3
                       else f"{num(ups[0])}--{num(ups[-1])} ({len(ups)} checkpoints)")
                fh.write(f"{label if n == 0 else ''} & {describe_networks(runs)} & {upd} & {num(episodes)} & "
                         f"{history} & {format_ages(ages)} \\\\\n")
        fh.write("\\bottomrule\n\\end{longtable}\n")


def _join(values):
    return ", ".join(values[:-1]) + " and " + values[-1] if len(values) > 1 else values[0]


def family_maps(family, runs):
    """The maps of one family in words, e.g. "structured 16, 23, 32; unstructured 16, 256"."""
    short = lambda r: ("s" if r["generator"] == "structured" else "u") + str(r["tiles"])
    if family in ("Study maps", "Density sweep"):
        parts = []
        for gen in ("structured", "unstructured"):
            tiles = sorted(r["tiles"] for r in runs if r["generator"] == gen)
            if tiles:
                parts.append(f"{gen} " + ", ".join(map(str, tiles)))
        return "; ".join(parts)
    if family.startswith("Width"):
        return "256-unit twins of " + _join([short(r) for r in sorted(runs, key=lambda r: (r["generator"], r["tiles"]))])
    if family == "Memoryless control":
        return ", ".join(short(r) for r in runs)
    if family == "Original maps":
        return ", ".join(f"Original {r['base'].split('_')[3].capitalize()}" for r in sorted(runs, key=lambda r: r["base"]))
    if family.startswith("Pilots"):
        return "map 96, structured 150 tiles: " + " / ".join(PILOT_NAMES[r["base"]] for r in runs)
    raise SystemExit(f"no description for family {family!r}")


def write_runs(rows, target):
    """One row per family: its maps in words, units, BPTT and the update each seed reached; a value that differs
    within a family is listed per run (pilots only, in the order of the maps), elsewhere it stops."""
    families = []
    for r in rows:
        if r["family"] not in families:
            families.append(r["family"])
    with open(target, "w") as fh:
        fh.write("% generated by scripts/mt2/paper_tables.py; do not edit by hand\n")
        fh.write("\\begin{table}[ht]\\centering\n\\caption{\\textbf{Training runs}, by family; generator, map size and "
                 "agents as in Table~\\ref{tab:supp_env}, other settings as in Table~\\ref{tab:supp_hp}. Maps are named "
                 "by their resource tiles (water and foliage, half each); seeds give the update each reached. Only the runs "
                 "behind a reported result are listed. Run IDs, "
                 "as in the configurations and source data: \\texttt{mt2\\_s64\\_}$\\langle$\\texttt{structds}$|$"
                 "\\texttt{unstr}$\\rangle$\\texttt{\\_tiles}$\\langle$tiles$\\rangle$ for the density sweep "
                 "(four digits), with \\texttt{\\_h256} for the twins and \\texttt{\\_nomem} for the memoryless control; \\texttt{mt2\\_t1\\_orig\\_}$\\langle$\\texttt{easy}$|$"
                 "\\texttt{hard}$\\rangle$\\texttt{\\_h64} for the original maps and \\texttt{pilot\\_m96\\_struct\\_}"
                 "$\\langle$\\texttt{tiles0150}$|$\\texttt{bptt16}$|$\\texttt{h512bptt32}$\\rangle$ for the pilots; "
                 "each followed by \\texttt{\\_s}$\\langle$seed$\\rangle$.}\\label{tab:supp_runs}\n"
                 "\\begin{tabular}{p{2.4cm}p{5.4cm}llp{2.4cm}}\n\\toprule\n"
                 "Family & Maps & Units & BPTT & Seeds: update \\\\\n\\midrule\n")
        for family in families:
            runs = [r for r in rows if r["family"] == family]
            if family.startswith("Pilots"):
                order = list(PILOT_NAMES)
                runs.sort(key=lambda r: order.index(r["base"]))
            cells = []
            for key in ("units", "bptt", "seeds"):
                vals = [num(r[key]) if key != "seeds" else r[key] for r in runs]
                if len(set(vals)) == 1:
                    cells.append(vals[0])
                elif family.startswith("Pilots"):
                    seeds = {v.split(": ")[0] for v in vals} if key == "seeds" else set()
                    if key == "seeds" and len(seeds) == 1 and all(v.count(": ") == 1 for v in vals):
                        cells.append(f"{seeds.pop()}: " + " / ".join(v.split(": ")[1] for v in vals))
                    else:
                        cells.append(" / ".join(vals))
                else:
                    raise SystemExit(f"{family}: runs differ in {key}: {sorted(set(vals))}")
            fh.write(f"{family} & {family_maps(family, runs)} & " + " & ".join(cells) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reached", required=True, help="CSV run,update from the cluster's progress files")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--collections", required=True,
                    help="CSV root,run,update,episodes,history,ages-joined-by-dashes from collection_list.py; "
                         "writes supp_collections.tex (with --sources)")
    ap.add_argument("--sources", required=True,
                    help="collection_sources.py output: the collections behind the reported results; only their "
                         "collections and runs are listed")
    args = ap.parse_args(argv)
    reached = {r[0]: int(r[1]) for r in csv.reader(open(args.reached)) if r and r[1].strip()}
    sources = read_sources(args.sources)
    used = {run for _, run, _ in sources}
    listed_runs = set()
    out = pathlib.Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    rows, family_cfg, run_cfgs = [], {}, {}
    for title, pattern, cset in FAMILIES:
        groups = defaultdict(dict)
        for run, update in reached.items():
            m = re.fullmatch(rf"({pattern})_s(\d)", run)
            if m and run in used:
                listed_runs.add(run)
                groups[m.group(1)][int(m.group(m.lastindex))] = update
        if not groups:
            raise SystemExit(f"no used runs for family {title!r}")
        for base in sorted(groups):
            path = CONFIGS / cset / f"{base}_s1.yaml"
            if not path.exists():
                raise SystemExit(f"{path} missing")
            cfg = load(path)
            env, train, rec = cfg["env"], cfg["train"], cfg["recurrent"]
            gen = env.get("new_generator") or "original"
            if gen not in GENERATORS:
                raise SystemExit(f"{base}: unknown generator {gen!r}")
            rows.append({"family": title, "base": base, "generator": GENERATORS[gen],
                         "tiles": None if GENERATORS[gen] == "original" else int(env["tiles"]),
                         "regrowth": float(env["resource_foliage_respawn"]), "units": int(rec["hidden_size"]),
                         "bptt": int(train["bptt_horizon"]), "seeds": seeds_cell(groups[base])})
            family_cfg.setdefault(title, cfg)
            run_cfgs[base] = cfg

    stray = sorted(r for r in used - listed_runs if not re.fullmatch(rf"({FILTERED})_s\d", r))
    if stray:
        raise SystemExit(f"runs behind a result in no family of Table supp_runs: {stray}")
    write_runs(rows, out / "supp_runs.tex")

    # columns: the runs each column stands for; a value is printed once only if all of them agree, and the
    # parameters that Table supp_runs lists per run are printed as "per run" where they differ
    columns = (("Study maps and sweep", r"mt2_s64_.*"), ("Original Hard", r"mt2_t1_orig_hard_h64"),
               ("Original Easy", r"mt2_t1_orig_easy_h64"), ("Pilots (map 96)", PILOTS))
    per_run = {"map_size", "num_agents", "resource_foliage_respawn"}
    lines = []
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
        lines.append(f"{label} & " + " & ".join(vals) + " \\\\\n")
    # the -1 on death is not in the configs: Neural MMO's default game (nmmo/core/game_api.py, Game.assign_dead_reward =
    # True) assigns it, and the "diff" reward wrapper passes it through (reward_wrapper.py); any other wrapper is refused
    for b, c in run_cfgs.items():
        rw = c["reward_wrapper"]
        if not (rw.get("use_custom_reward") is True and rw.get("reward_function") == "diff"):
            raise SystemExit(f"{b}: reward wrapper is not the custom diff reward; the reward on death is unknown")
        if float(rw.get("exploration_weight", 0) or 0) != 0:   # the table states no novelty bonus
            raise SystemExit(f"{b}: exploration bonus {rw['exploration_weight']}; the environment table omits it")
    lines.append("Reward on death & " + " & ".join(["$-1$"] * len(columns)) + " \\\\\n")
    note = ("A value \\emph{per run} is given in Table~\\ref{tab:supp_runs}. "
            if any("per run" in line for line in lines) else "")   # only when a cell uses it
    with open(out / "supp_env.tex", "w") as fh:
        fh.write("% generated by scripts/mt2/paper_tables.py; do not edit by hand\n")
        fh.write("\\begin{table}[ht]\\centering\n\\caption{\\textbf{Environment parameters} by map family. " + note +
                 "The playing area is the central "
                 "$(\\text{map}/2+1)^2$ tiles of the map ($33\\times33$ at 64), enclosed by a void border.}\\label{tab:supp_env}\n\\small\n"
                 "\\resizebox{\\linewidth}{!}{\\begin{tabular}{l" + "r" * len(columns) + "}\n\\toprule\n")
        fh.write("Parameter & " + " & ".join(c[0] for c in columns) + " \\\\\n\\midrule\n")
        fh.writelines(lines)
        fh.write("\\bottomrule\n\\end{tabular}}\n\\end{table}\n")

    train = family_cfg["Density sweep"]["train"]
    with open(out / "supp_hp.tex", "w") as fh:
        fh.write("% generated by scripts/mt2/paper_tables.py; do not edit by hand\n")
        fh.write("\\begin{table}[ht]\\centering\n\\caption{\\textbf{Training hyperparameters} (PPO, all runs unless "
                 "Table~\\ref{tab:supp_runs} states otherwise).}\\label{tab:supp_hp}\n\\small\n"
                 "\\begin{tabular}{lr}\n\\toprule\n")
        keys = ("learning_rate", "total_timesteps", "batch_size", "anneal_lr")
        for b, c in run_cfgs.items():
            if any(c["train"][k] != train[k] for k in keys):
                raise SystemExit(f"{b}: learning-rate schedule differs from the other runs")
        fh.write(f"Learning rate (Adam, $\\epsilon = 10^{{-5}}$), decaying linearly & {lr_cell(train)} \\\\\n")
        for key, label in HP_KEYS:
            if key not in train:
                raise SystemExit(f"{key} missing from the training config")
            fh.write(f"{label} & {num(train[key])} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    zero = {run for _, run, u in sources if u == 0 and re.fullmatch(UPDATE0_REPORTED, run)}
    expected = {f"mt2_s64_structds_tiles0064_s{s}" for s in (1, 2, 3)}
    if zero != expected:
        raise SystemExit(f"update 0 behind the behaviour along training: expected {sorted(expected)}, got {sorted(zero)}")
    write_collections(args.collections, out / "supp_collections.tex", sources)
    print(f"{len(rows)} runs in {len(FAMILIES)} families -> {out}")


if __name__ == "__main__":
    main()
