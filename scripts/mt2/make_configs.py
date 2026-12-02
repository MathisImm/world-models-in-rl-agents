#!/usr/bin/env python3
"""Generate the training configs of the study (mt2).

Every config is a copy of a published run config (configs/mt2/base/) with a small set of keys changed (comments
and all other settings are kept verbatim):
  * sweeps       : base = sweep.yaml (published unstructured sweep, job 273)
  * longitudinal : base = structured_big.yaml (published Structured Big run, job 5600)
Changes: novelty bonus off, generator, map size/centre, tiles, foliage regrowth, seed, map_seed (seed x 10M),
stop_update, lstm_reset (recurrent state reset at episode boundaries), W&B mode/group.
  * table1       : bases = table1_<name>.yaml, the published Table 1 runs 251 (Original Easy), 252 (Original Hard),
                   195 (Structured) and 175 (Unstructured), rerun once up to their Table 1 checkpoints; only seed, map_seed,
                   stop_update, lstm_reset and W&B change (validated against the base config). The Structured Big
                   rerun is pilot_m96_sbig_long_s1.

`total_timesteps` stays at the published value (sweeps 3e9, Structured Big 1e9), so the linear learning-rate
annealing, which is scheduled over total_timesteps // batch_size updates, is identical to the published runs at
every update and any run can be continued. `stop_update` ends training earlier.

Output: configs/mt2/<set>/<run>.yaml and configs/mt2/runs.csv. Re-running overwrites only these files; runs.csv
names each run's base config by its path.
"""
import csv
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "configs" / "mt2"
BASES = ROOT / "configs" / "mt2" / "base"
SWEEP_BASE = BASES / "sweep.yaml"
LONG_BASE = BASES / "structured_big.yaml"
REWARD_WRAPPER = ROOT / "src" / "rlmt_repro" / "training" / "agent_zoo" / "basic" / "reward_wrapper.py"
SWEEP_TOTAL_TIMESTEPS = 3_000_000_000   # published sweeps (jobs 270-313)
LONG_TOTAL_TIMESTEPS = 1_000_000_000    # published Structured Big (job 5600)
SWEEP_STOP_UPDATE = 5_000
LONG_STOP_UPDATE = 4_000
SEEDS = [1, 2, 3, 4, 5]
REGROWTH_BASE = 0.10                    # resource sweeps (as published)
REGROWTH_LEVELS = [0.01, 0.05, 0.15, 0.20]   # 0.10 is the middle shared level of the resource sweep
WANDB_MODE = "online"
# The structured map-96 tiles-40 runs keep a checkpoint every 50 updates for the log-spaced probe schedule.
LONGITUDINAL_SWEEP_RUNS = {(96, "struct", 40)}
DEFAULT_CHECKPOINT_INTERVAL, LONGITUDINAL_CHECKPOINT_INTERVAL = 100, 50
# Hidden-256 twins at the extremes of the unstructured regrowth sweep, and two pilot twins.
SWEEP_HIDDEN, WIDTH_TWIN_HIDDEN = 64, 256
WIDTH_TWIN_REGROWTH = [0.01, 0.20]
PILOT_WIDTH_TWINS = [(96, "unstr", 24), (96, "struct", 24)]
# Per-seed map sets. Map seeds are map_seed + idx + 1 for training, +500,000 for probe-train and +1,000,000 for
# probe-test maps, so one run spans < 1.02M seeds; the published runs used map_seed 0.
MAP_SEED_SPACING = 10_000_000
# The map designs of the published Table 1, rerun once with the mt2 code up to their Table 1 checkpoints.
# Everything else is kept, including 195's novelty bonus. The original generator seeds maps by index only
# (AdaptedTerrain), so 251/252 keep map_seed 0: their training maps are the published ones.
TABLE1 = [  # (name, published job, total_timesteps, stop_update = checkpoint reported in Table 1)
    ("orig_easy", 251, 300_000_000, 4_577),
    ("orig_hard", 252, 300_000_000, 4_577),
    ("structured", 195, 2_000_000_000, 4_000),
    ("unstructured", 175, 2_000_000_000, 4_000),
]
TABLE1_SEED = 1
# Configs written by hand from a generated one, indexed here and not rewritten: (set, run, W&B group, note).
HAND_WRITTEN = [
    *[("sweep64", f"mt2_s64_{run}_h256_s1", "mt2_sweep64", f"copy of mt2_s64_{run}_s1 with hidden 256 (not generated)")
      for run in ("structds_tiles0016", "structds_tiles0064", "structds_regrow0125", "structds_regrow2000",
                  "unstr_tiles0016", "unstr_tiles0256")],
    ("pilot", "pilot_m96_struct_bptt16_s1", "mt2_capacity",
     "copy of pilot_m96_struct_tiles0150_s1 with bptt_horizon 16 (not generated)"),
    ("pilot", "pilot_m96_struct_h512bptt32_s1", "mt2_capacity",
     "copy of pilot_m96_struct_tiles0150_s1 with hidden 512 and bptt_horizon 32 (not generated)"),
]
INDEX_SEEDED_GENERATORS = ("original",)
TABLE1_CHANGED = {("basic", "train", "seed"), ("basic", "train", "stop_update"), ("basic", "train", "lstm_reset"),
                  ("basic", "env", "map_seed"), ("wandb", "mode"), ("wandb", "group")}
# 64-unit twins of the two original-generator designs, two seeds each, so the paper's own environment
# can be read with the same width as every pilot and sweep run (the published runs are 128 units, kept as they are).
# They are trained like the sweep, not like Table 1: the published 300M-step schedule anneals the learning rate to zero
# at update 4,577, so the twins take the sweep's 3B-step schedule and stop at its 5,000, which makes every
# 64-unit run comparable at the same update and learning rate. The maps stay the published ones.
TABLE1_WIDTH_TWINS = [("orig_easy", 64, [1, 2]), ("orig_hard", 64, [1, 2])]
TABLE1_WIDTH_KEYS = {("basic", sub, key) for sub in ("policy", "recurrent") for key in ("input_size", "hidden_size")}
TABLE1_TWIN_SCHEDULE_KEYS = {("basic", "train", "total_timesteps")}

GRIDS = {  # candidate tile grids per map size
    48: dict(unstr=[16, 20, 25, 30, 50, 80, 160], struct=[16, 20, 25, 30], mid=30),
    64: dict(unstr=[16, 25, 40, 63, 128, 272], struct=[16, 25, 40, 63], mid=40),
    96: dict(unstr=[24, 40, 64, 100, 150, 300, 600], struct=[24, 40, 64, 100, 150], mid=64),
}
PILOT = [(64, 16), (64, 63), (96, 24), (96, 150)]   # pilots: sparsest and densest shared level per candidate
GEN = {"unstr": "unstructured", "struct": "structured_new", "structd": "structured_dense",
       "structds": "structured_dense_shuffled"}
SWEEP_GENS = ("unstr", "struct")   # the pilots and the grids; the prototype uses structured_dense instead
# Prototype sweep: one seed on the published map size, abundance chosen by density (tiles / map_center^2)
# instead of tile count. The pilots learn nothing below ~2 % density, while the published sweeps span 3.5-28 % and
# job 175 learned at 4.1 % without a novelty bonus. Structured maps allow at most one resource per 3x3 view, which the
# new structured_dense generator packs up to 8 % (structured_new jams at 6.6 %).
PROTO_MAP = 48                       # 24 x 24 playable cells, 10 agents: the published sweep setting
PROTO_GENS = ("unstr", "structd")
PROTO_TILES = [12, 20, 40]           # 2.1, 3.5, 6.9 % of the playable area, the same counts for both generators
PROTO_EXTRA = {"unstr": [160]}       # 27.8 %: the abundant anchor, above what one resource per view allows
PROTO_MID = 20                       # abundance level of the regrowth contrast
PROTO_REGROWTH = 0.01                # slow regrowth against the ladder's 0.10, as in the published regrowth sweep
PROTO_REGROWTH_GEN = "unstr"         # the published regrowth sweep is unstructured
PROTO_SEED = 1
PROTO_STOP_UPDATE = 1_000            # the pilots and the published longitudinal runs separate learning from
                                     # no learning well before this, so the prototype only has to reach it
# The main sweep: map 64; tile counts on a sqrt(2) ladder, 16 * 2^(k/2),
# dense in the hard band and doubling above (1.5-23.5 % of the 33 x 33 playable area); structured maps from
# structured_dense_shuffled (one resource per 3 x 3 window, random types, never short at 64); regrowth sweep at 32 tiles
# with regrowth doubling around the shared 0.10; every run saves a checkpoint every 25 updates (any condition can serve
# the longitudinal study); all seeds stop at 2,000 updates and seed 1 of every condition continues to 5,000.
SWEEP = dict(set="sweep64", size=64, gens=("unstr", "structds"),
             tiles=dict(unstr=[16, 23, 32, 45, 64, 128, 256], structds=[16, 23, 32, 45, 64]), mid=32,
             regrowth=[0.0125, 0.025, 0.05, 0.20], twin_regrowth=[0.0125, 0.20], stop=2_000, extended_seed=1,
             extended_stop=5_000, interval=25)
LONG_CHECKPOINT_INTERVAL = 25        # longitudinal set: checkpoints every 25 updates
# The memoryless control - twins of the reference run with train.memoryless, i.e. the same network with its
# recurrent state reset before every step (a gated feedforward layer). Same seeds and stopping pattern as the sweep, so
# seeds 2-5 can be continued to 5,000 on the unchanged schedule.
MEMORYLESS_TWINS = [("structds", 64)]
# The onset of the memory on the reference: by update 25, the first saved checkpoint, it is already there.
# The reference's first EARLY_STOP updates again, with a checkpoint at every update, seeds 1 and 2 - the same configs
# otherwise, so the learning-rate schedule and maps are the reference's; a replicate of its early phase, not the same
# trajectory (training is not bit-for-bit reproducible).
EARLY_RUNS = [("structds", 64, s) for s in (1, 2)]
EARLY_STOP = 50


def section_bounds(text, section):
    """Start and end offsets of the body of a top-level YAML section."""
    m = re.search(rf"(?:^|\n){re.escape(section)}:[ \t]*\n", text)
    assert m, f"section {section} not found"
    nxt = re.search(r"\n(?=[A-Za-z_][\w-]*:)", text[m.end():])
    return m.end(), (m.end() + nxt.start() + 1) if nxt else len(text)


def set_key(text, key, value, section="basic"):
    """Replace the first `key: ...` inside the given top-level section (inline comments are kept)."""
    s, e = section_bounds(text, section)
    pat = re.compile(rf"^(\s+{re.escape(key)}:)[^\n#]*(#[^\n]*)?$", re.M)
    new, n = pat.subn(lambda m: f"{m.group(1)} {value}" + (f"  {m.group(2)}" if m.group(2) else ""), text[s:e], count=1)
    assert n == 1, f"key {key} not found in {section}"
    return text[:s] + new + text[e:]


def set_sub_key(text, subsection, key, value, section="basic"):
    """Replace `key: ...` inside one two-space-indented subsection (e.g. policy, recurrent) of a top-level section."""
    s, e = section_bounds(text, section)
    body = text[s:e]
    m = re.search(rf"^  {re.escape(subsection)}:[ \t]*(#[^\n]*)?\n", body, re.M)
    assert m, f"subsection {subsection} not found in {section}"
    nxt = re.search(r"^  [A-Za-z_]", body[m.end():], re.M)
    start, end = m.end(), (m.end() + nxt.start()) if nxt else len(body)
    pat = re.compile(rf"^(\s+{re.escape(key)}:)[^\n#]*(#[^\n]*)?$", re.M)
    new, n = pat.subn(lambda x: f"{x.group(1)} {value}" + (f"  {x.group(2)}" if x.group(2) else ""), body[start:end], count=1)
    assert n == 1, f"key {key} not found in {section}.{subsection}"
    return text[:s] + body[:start] + new + body[end:] + text[e:]


def add_key_after(text, anchor, key, value, section="basic"):
    """Insert `key: value` on the line after the first `anchor:` inside the section, at the same indentation."""
    s, e = section_bounds(text, section)
    body = text[s:e]
    assert not re.search(rf"^\s+{re.escape(key)}:", body, re.M), f"key {key} already present in {section}"
    m = re.search(rf"^([ \t]+){re.escape(anchor)}:[^\n]*$", body, re.M)
    assert m, f"anchor {anchor} not found in {section}"
    body = body[:m.end()] + f"\n{m.group(1)}{key}: {value}" + body[m.end():]
    return text[:s] + body + text[e:]


def base_text(path, total_timesteps):
    text = path.read_text()
    found = yaml.safe_load(text)["basic"]["train"]["total_timesteps"]
    assert found == total_timesteps, f"{path.name}: total_timesteps {found} != {total_timesteps}"
    return text


def wandb_keys(text, set_name):
    text = add_key_after(text, "project", "mode", f'"{WANDB_MODE}"', section="wandb")
    return set_key(text, "group", f'"mt2_{set_name}"', section="wandb")


def checkpoint_interval(size, gen, tiles, regrowth):
    longitudinal = (size, gen, tiles) in LONGITUDINAL_SWEEP_RUNS and regrowth == REGROWTH_BASE
    return LONGITUDINAL_CHECKPOINT_INTERVAL if longitudinal else DEFAULT_CHECKPOINT_INTERVAL


def sweep_config(set_name, size, gen, tiles, regrowth, seed, hidden=SWEEP_HIDDEN, stop_update=SWEEP_STOP_UPDATE, interval=None):
    t = base_text(SWEEP_BASE, SWEEP_TOTAL_TIMESTEPS)
    if hidden != SWEEP_HIDDEN:
        for sub in ("policy", "recurrent"):
            for key in ("input_size", "hidden_size"):
                t = set_sub_key(t, sub, key, hidden)
    for k, v in [("new_generator", f'"{GEN[gen]}"'), ("map_size", size), ("map_center", size // 2), ("tiles", tiles),
                 ("resource_foliage_respawn", regrowth), ("exploration_weight", 0.0), ("exploration_type", "None"),
                 ("seed", seed), ("checkpoint_interval", interval if interval is not None
                                  else checkpoint_interval(size, gen, tiles, regrowth))]:
        t = set_key(t, k, v)
    t = add_key_after(t, "total_timesteps", "stop_update", stop_update)
    t = add_key_after(t, "stop_update", "lstm_reset", "true")
    t = add_key_after(t, "num_maps", "map_seed", seed * MAP_SEED_SPACING)
    return wandb_keys(t, set_name)


def long_config(set_name, seed, interval=None):
    t = set_key(base_text(LONG_BASE, LONG_TOTAL_TIMESTEPS), "seed", seed)
    if interval is not None:
        t = set_key(t, "checkpoint_interval", interval)
    t = add_key_after(t, "total_timesteps", "stop_update", LONG_STOP_UPDATE)
    t = add_key_after(t, "stop_update", "lstm_reset", "true")
    t = add_key_after(t, "num_maps", "map_seed", seed * MAP_SEED_SPACING)
    return wandb_keys(t, set_name)


def rel(path):
    """A path relative to the repository root, as runs.csv gives it."""
    return str(path.relative_to(ROOT))


def table1_base(job):
    """The base config of a Table 1 run, by its published job."""
    return BASES / f"table1_{next(n for n, j, _, _ in TABLE1 if j == job)}.yaml"


def table1_config(job, total_timesteps, stop_update, seed, map_seed, hidden=None, train_total=None):
    t = set_key(base_text(table1_base(job), total_timesteps), "seed", seed)
    if train_total is not None:
        t = set_key(t, "total_timesteps", f"{train_total:_}")   # basic.train, not the debug section
    if hidden is not None:
        for sub in ("policy", "recurrent"):
            for key in ("input_size", "hidden_size"):
                t = set_sub_key(t, sub, key, hidden)
    t = add_key_after(t, "total_timesteps", "stop_update", stop_update)
    t = add_key_after(t, "stop_update", "lstm_reset", "true")
    t = add_key_after(t, "num_maps", "map_seed", map_seed)
    return wandb_keys(t, "table1")


def flatten(d, prefix=()):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, prefix + (k,)))
        else:
            out[prefix + (k,)] = v
    return out


def validate_table1(row):
    """A Table 1 rerun config differs from its published base only in TABLE1_CHANGED, with the intended values."""
    new = flatten(yaml.safe_load((ROOT / row["config"]).read_text()))
    old = flatten(yaml.safe_load((ROOT / row["base"]).read_text()))
    changed = {k for k in new.keys() | old.keys() if new.get(k, "<missing>") != old.get(k, "<missing>")}
    twin = re.search(r"_h\d+_s\d+$", row["run"]) is not None
    allowed = TABLE1_CHANGED | (TABLE1_WIDTH_KEYS | TABLE1_TWIN_SCHEDULE_KEYS if twin else set())
    assert changed <= allowed, f"{row['run']}: unexpected changes {sorted(changed - allowed)}"
    expected = {("basic", "train", "seed"): row["seed"], ("basic", "train", "stop_update"): row["stop_update"],
                ("basic", "train", "lstm_reset"): True, ("basic", "env", "map_seed"): row["map_seed"],
                ("wandb", "mode"): WANDB_MODE, ("wandb", "group"): "mt2_table1"}
    if twin:
        expected.update({k: row["hidden"] for k in TABLE1_WIDTH_KEYS})
        expected[("basic", "train", "total_timesteps")] = SWEEP_TOTAL_TIMESTEPS
    bad = {k: (new.get(k), v) for k, v in expected.items() if new.get(k) != v}
    assert not bad, f"{row['run']}: {bad}"
    updates = new[("basic", "train", "total_timesteps")] // new[("basic", "train", "batch_size")]
    assert 0 < row["stop_update"] <= updates, f"{row['run']}: stop_update beyond {updates} updates"
    if new[("basic", "env", "new_generator")] in INDEX_SEEDED_GENERATORS:
        assert row["map_seed"] == 0, f"{row['run']}: the original generator ignores map_seed"


def validate(row):
    """Re-read a written config and check every key this script sets."""
    c = yaml.safe_load((ROOT / row["config"]).read_text())
    env, train = c["basic"]["env"], c["basic"]["train"]
    holders = [sec for sec, sub in c["basic"].items() if isinstance(sub, dict) and "exploration_weight" in sub]
    if row["gen"] == "sbig":
        # The published 5600 config has no exploration keys; the reward wrapper's default is no bonus.
        assert holders == [], f"{row['run']}: unexpected exploration_weight in {holders}"
        assert re.search(r"^\s+exploration_weight=0,$", REWARD_WRAPPER.read_text(), re.M), "reward wrapper default changed"
    else:
        assert holders == ["reward_wrapper"], f"{row['run']}: exploration_weight found in {holders}"
    checks = {
        "seed": (train["seed"], row["seed"]),
        "map_seed": (env["map_seed"], row["map_seed"]),
        "stop_update": (train["stop_update"], row["stop_update"]),
        "policy.input_size": (c["basic"]["policy"]["input_size"], row["hidden"]),
        "policy.hidden_size": (c["basic"]["policy"]["hidden_size"], row["hidden"]),
        "recurrent.input_size": (c["basic"]["recurrent"]["input_size"], row["hidden"]),
        "recurrent.hidden_size": (c["basic"]["recurrent"]["hidden_size"], row["hidden"]),
        "checkpoint_interval": (train["checkpoint_interval"], row["checkpoint_interval"]),
        "lstm_reset": (train["lstm_reset"], True),
        "total_timesteps": (train["total_timesteps"], row["total_timesteps"]),
        "map_size": (env["map_size"], row["map_size"]),
        "map_center": (env["map_center"], row["map_size"] // 2),
        "tiles": (env["tiles"], row["tiles"]),
        "resource_foliage_respawn": (env["resource_foliage_respawn"], row["regrowth"]),
        "wandb.mode": (c["wandb"]["mode"], WANDB_MODE),
        "wandb.group": (c["wandb"]["group"], row.get("wandb_group", f"mt2_{row['set']}")),
    }
    if row["gen"] != "sbig":
        checks["new_generator"] = (env["new_generator"], GEN[row["gen"]])
        checks["exploration_weight"] = (c["basic"]["reward_wrapper"]["exploration_weight"], 0.0)
    checks["memoryless"] = (bool(train.get("memoryless", False)), "_nomem_" in row["run"])
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    assert not bad, f"{row['run']}: {bad}"


def hand_written_row(set_name, run, group, note):
    """The index row of a hand-written config, read from the file (validate then checks it like a generated one)."""
    path = OUT / set_name / f"{run}.yaml"
    c = yaml.safe_load(path.read_text())["basic"]
    env, train = c["env"], c["train"]
    manip = re.search(r"_(tiles|regrow)\d", run)
    return dict(set=set_name, run=run, config=str(path.relative_to(ROOT)), map_size=env["map_size"],
                gen={v: k for k, v in GEN.items()}[env["new_generator"]], manip=manip.group(1) if manip else "tiles",
                tiles=env["tiles"], regrowth=env["resource_foliage_respawn"], seed=train["seed"],
                hidden=c["recurrent"]["hidden_size"], map_seed=env["map_seed"], stop_update=train["stop_update"],
                checkpoint_interval=train["checkpoint_interval"], total_timesteps=train["total_timesteps"],
                base=rel(SWEEP_BASE), note=note, wandb_group=group)


def main():
    rows = []

    def write(set_name, run, text, **meta):
        path = OUT / set_name / f"{run}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        meta.setdefault("hidden", SWEEP_HIDDEN)  # every sweep base config has hidden 64 (checked in validate)
        meta.setdefault("map_seed", meta["seed"] * MAP_SEED_SPACING)
        rows.append(dict(set=set_name, run=run, config=str(path.relative_to(ROOT)), **meta))

    lvl = lambda x: f"{int(round(x * 100)):03d}"
    sweep_meta = dict(total_timesteps=SWEEP_TOTAL_TIMESTEPS, stop_update=SWEEP_STOP_UPDATE, base=rel(SWEEP_BASE))
    long_meta = dict(map_size=96, gen="sbig", manip="long", tiles=40, regrowth=0.05, total_timesteps=LONG_TOTAL_TIMESTEPS,
                     stop_update=LONG_STOP_UPDATE, base=rel(LONG_BASE), hidden=256)
    for size, tiles in PILOT:
        for gen in SWEEP_GENS:
            write("pilot", f"pilot_m{size}_{gen}_tiles{tiles:04d}_s1", sweep_config("pilot", size, gen, tiles, REGROWTH_BASE, 1),
                  map_size=size, gen=gen, manip="tiles", tiles=tiles, regrowth=REGROWTH_BASE, seed=1, **sweep_meta,
                  checkpoint_interval=checkpoint_interval(size, gen, tiles, REGROWTH_BASE))
    write("pilot", "pilot_m96_sbig_long_s1", long_config("pilot", 1), seed=1, **long_meta, checkpoint_interval=50,
          note="Structured Big reference")
    proto_meta = dict(sweep_meta, stop_update=PROTO_STOP_UPDATE)
    for gen in PROTO_GENS:
        for tiles in PROTO_TILES + PROTO_EXTRA.get(gen, []):
            write("proto", f"mt2_proto_m{PROTO_MAP}_{gen}_tiles{tiles:04d}_s{PROTO_SEED}",
                  sweep_config("proto", PROTO_MAP, gen, tiles, REGROWTH_BASE, PROTO_SEED, stop_update=PROTO_STOP_UPDATE),
                  map_size=PROTO_MAP, gen=gen, manip="tiles", tiles=tiles, regrowth=REGROWTH_BASE, seed=PROTO_SEED,
                  **proto_meta, checkpoint_interval=DEFAULT_CHECKPOINT_INTERVAL,
                  note=f"prototype sweep, {tiles / (PROTO_MAP // 2) ** 2:.1%} of the playable area")
    write("proto", f"mt2_proto_m{PROTO_MAP}_{PROTO_REGROWTH_GEN}_regrow{lvl(PROTO_REGROWTH)}_s{PROTO_SEED}",
          sweep_config("proto", PROTO_MAP, PROTO_REGROWTH_GEN, PROTO_MID, PROTO_REGROWTH, PROTO_SEED,
                       stop_update=PROTO_STOP_UPDATE),
          map_size=PROTO_MAP, gen=PROTO_REGROWTH_GEN, manip="regrow", tiles=PROTO_MID, regrowth=PROTO_REGROWTH,
          seed=PROTO_SEED, **proto_meta, checkpoint_interval=DEFAULT_CHECKPOINT_INTERVAL,
          note="prototype regrowth contrast at the mid abundance level")
    for size, g in GRIDS.items():
        set_name = f"map{size}"
        for gen in SWEEP_GENS:
            for tiles in g[gen]:
                for s in SEEDS:
                    write(set_name, f"mt2_m{size}_{gen}_tiles{tiles:04d}_s{s}", sweep_config(set_name, size, gen, tiles, REGROWTH_BASE, s),
                          map_size=size, gen=gen, manip="tiles", tiles=tiles, regrowth=REGROWTH_BASE, seed=s, **sweep_meta,
                          checkpoint_interval=checkpoint_interval(size, gen, tiles, REGROWTH_BASE),
                          note="followed through training" if checkpoint_interval(size, gen, tiles, REGROWTH_BASE) == LONGITUDINAL_CHECKPOINT_INTERVAL else "")
            for r in REGROWTH_LEVELS:
                for s in SEEDS:
                    write(set_name, f"mt2_m{size}_{gen}_regrow{lvl(r)}_s{s}", sweep_config(set_name, size, gen, g["mid"], r, s),
                          map_size=size, gen=gen, manip="regrow", tiles=g["mid"], regrowth=r, seed=s, **sweep_meta,
                          checkpoint_interval=checkpoint_interval(size, gen, g["mid"], r))
    sweep = SWEEP
    lvl4 = lambda x: f"{int(round(x * 10000)):04d}"  # 0.0125 -> 0125, 0.2 -> 2000 (the 0.01-step names above cannot hold 0.0125)
    for gen in sweep["gens"]:
        for s in SEEDS:
            stop = sweep["extended_stop"] if s == sweep["extended_seed"] else sweep["stop"]
            meta = dict(sweep_meta, stop_update=stop)
            ext = f"extended to {stop:,} updates" if stop != sweep["stop"] else ""
            for tiles in sweep["tiles"][gen]:
                write(sweep["set"], f"mt2_s64_{gen}_tiles{tiles:04d}_s{s}",
                      sweep_config(sweep["set"], sweep["size"], gen, tiles, REGROWTH_BASE, s, stop_update=stop,
                                   interval=sweep["interval"]),
                      map_size=sweep["size"], gen=gen, manip="tiles", tiles=tiles, regrowth=REGROWTH_BASE, seed=s, **meta,
                      checkpoint_interval=sweep["interval"],
                      note=ext)
            for r in sweep["regrowth"]:
                write(sweep["set"], f"mt2_s64_{gen}_regrow{lvl4(r)}_s{s}",
                      sweep_config(sweep["set"], sweep["size"], gen, sweep["mid"], r, s, stop_update=stop,
                                   interval=sweep["interval"]),
                      map_size=sweep["size"], gen=gen, manip="regrow", tiles=sweep["mid"], regrowth=r, seed=s, **meta,
                      checkpoint_interval=sweep["interval"], note=ext)
    for r in sweep["twin_regrowth"]:
        for s in SEEDS:
            stop = sweep["extended_stop"] if s == sweep["extended_seed"] else sweep["stop"]
            write(sweep["set"], f"mt2_s64_unstr_regrow{lvl4(r)}_h{WIDTH_TWIN_HIDDEN}_s{s}",
                  sweep_config(sweep["set"], sweep["size"], "unstr", sweep["mid"], r, s, hidden=WIDTH_TWIN_HIDDEN,
                               stop_update=stop, interval=sweep["interval"]),
                  map_size=sweep["size"], gen="unstr", manip="regrow", tiles=sweep["mid"], regrowth=r, seed=s,
                  hidden=WIDTH_TWIN_HIDDEN, **dict(sweep_meta, stop_update=stop), checkpoint_interval=sweep["interval"],
                  note="width twin (hidden 256)")
    for s in SEEDS:
        write("longitudinal", f"mt2_m96_sbig_long_s{s}", long_config("longitudinal", s, interval=LONG_CHECKPOINT_INTERVAL),
              seed=s, **long_meta, checkpoint_interval=LONG_CHECKPOINT_INTERVAL,
              note="fallback, not used")
    for gen, tiles in MEMORYLESS_TWINS:
        for s in SEEDS:
            stop = sweep["extended_stop"] if s == sweep["extended_seed"] else sweep["stop"]
            text = sweep_config(sweep["set"], sweep["size"], gen, tiles, REGROWTH_BASE, s, stop_update=stop,
                                interval=sweep["interval"])
            write(sweep["set"], f"mt2_s64_{gen}_tiles{tiles:04d}_nomem_s{s}",
                  add_key_after(text, "lstm_reset", "memoryless", "true"),
                  map_size=sweep["size"], gen=gen, manip="tiles", tiles=tiles, regrowth=REGROWTH_BASE, seed=s,
                  **dict(sweep_meta, stop_update=stop), checkpoint_interval=sweep["interval"],
                  note="memoryless control: recurrent state reset before every step")
    for gen, tiles, s in EARLY_RUNS:
        write(sweep["set"], f"mt2_s64_{gen}_tiles{tiles:04d}_early_s{s}",
              sweep_config(sweep["set"], sweep["size"], gen, tiles, REGROWTH_BASE, s, stop_update=EARLY_STOP, interval=1),
              map_size=sweep["size"], gen=gen, manip="tiles", tiles=tiles, regrowth=REGROWTH_BASE, seed=s,
              **dict(sweep_meta, stop_update=EARLY_STOP), checkpoint_interval=1,
              note="early phase of the reference, a checkpoint at every update")
    for size, gen, tiles in PILOT_WIDTH_TWINS:
        write("pilot", f"pilot_m{size}_{gen}_tiles{tiles:04d}_h{WIDTH_TWIN_HIDDEN}_s1",
              sweep_config("pilot", size, gen, tiles, REGROWTH_BASE, 1, hidden=WIDTH_TWIN_HIDDEN),
              map_size=size, gen=gen, manip="tiles", tiles=tiles, regrowth=REGROWTH_BASE, seed=1, hidden=WIDTH_TWIN_HIDDEN,
              **sweep_meta, checkpoint_interval=checkpoint_interval(size, gen, tiles, REGROWTH_BASE), note="width twin (hidden 256)")
    for size, g in GRIDS.items():
        for r in WIDTH_TWIN_REGROWTH:
            for s in SEEDS:
                write(f"map{size}", f"mt2_m{size}_unstr_regrow{lvl(r)}_h{WIDTH_TWIN_HIDDEN}_s{s}",
                      sweep_config(f"map{size}", size, "unstr", g["mid"], r, s, hidden=WIDTH_TWIN_HIDDEN),
                      map_size=size, gen="unstr", manip="regrow", tiles=g["mid"], regrowth=r, seed=s, hidden=WIDTH_TWIN_HIDDEN,
                      **sweep_meta, checkpoint_interval=checkpoint_interval(size, "unstr", g["mid"], r), note="width twin (hidden 256)")
    for name, job, total, stop in TABLE1:
        base = yaml.safe_load(table1_base(job).read_text())["basic"]
        env = base["env"]
        map_seed = 0 if env["new_generator"] in INDEX_SEEDED_GENERATORS else TABLE1_SEED * MAP_SEED_SPACING
        notes = ["rerun of the published configuration"]
        if base["reward_wrapper"].get("exploration_weight", 0.0):
            notes.append(f"novelty bonus {base['reward_wrapper']['exploration_weight']} as published")
        if map_seed == 0:
            notes.append("original generator seeds maps by index: published training maps")
        write("table1", f"mt2_t1_{name}_s{TABLE1_SEED}", table1_config(job, total, stop, TABLE1_SEED, map_seed),
              map_size=env["map_size"], gen=env["new_generator"], manip="table1", tiles=env["tiles"],
              regrowth=env["resource_foliage_respawn"], seed=TABLE1_SEED, hidden=base["recurrent"]["hidden_size"],
              map_seed=map_seed, stop_update=stop, checkpoint_interval=base["train"]["checkpoint_interval"],
              total_timesteps=total, base=rel(table1_base(job)), note="; ".join(notes))
    for name, hidden, seeds in TABLE1_WIDTH_TWINS:
        job, total, stop = next((j, t, st) for n, j, t, st in TABLE1 if n == name)
        env = yaml.safe_load(table1_base(job).read_text())["basic"]["env"]
        if env["new_generator"] not in INDEX_SEEDED_GENERATORS:
            raise ValueError(f"{name}: width twins are defined for the index-seeded original generator only")
        for seed in seeds:
            write("table1", f"mt2_t1_{name}_h{hidden}_s{seed}",
                  table1_config(job, total, SWEEP_STOP_UPDATE, seed, 0, hidden=hidden, train_total=SWEEP_TOTAL_TIMESTEPS),
                  map_size=env["map_size"], gen=env["new_generator"], manip="table1", tiles=env["tiles"],
                  regrowth=env["resource_foliage_respawn"], seed=seed, hidden=hidden, map_seed=0,
                  stop_update=SWEEP_STOP_UPDATE,
                  checkpoint_interval=yaml.safe_load(table1_base(job)
                                                     .read_text())["basic"]["train"]["checkpoint_interval"],
                  total_timesteps=SWEEP_TOTAL_TIMESTEPS, base=rel(table1_base(job)),
                  note="width twin of the published-configuration rerun; sweep schedule (3e9 steps, stop at 5,000); published maps")
    for set_name, run, group, note in HAND_WRITTEN:
        rows.append(hand_written_row(set_name, run, group, note))
    for r in rows:
        (validate_table1 if r["set"] == "table1" else validate)(r)
    fields = ["set", "run", "config", "map_size", "gen", "manip", "tiles", "regrowth", "seed", "hidden", "map_seed", "stop_update", "checkpoint_interval",
              "total_timesteps", "base", "note"]
    with open(OUT / "runs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"wrote and validated {len(rows)} configs")


if __name__ == "__main__":
    main()
