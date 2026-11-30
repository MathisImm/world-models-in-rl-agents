import re
"""The two formatting rules the generated supplement tables rest on."""
import importlib.util
import pathlib

import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "mt2" / "paper_tables.py"
_spec = importlib.util.spec_from_file_location("paper_tables", _path)
pt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pt)


def test_seeds_with_the_same_update_merge_only_when_consecutive():
    assert pt.seeds_cell({1: 5000, 2: 2000, 3: 2000, 4: 2000, 5: 2000}) == "1: 5{,}000; 2--5: 2{,}000"
    assert pt.seeds_cell({1: 4679, 2: 1266, 3: 2000, 4: 2000, 5: 1922}) == "1: 4{,}679; 2: 1{,}266; 3--4: 2{,}000; 5: 1{,}922"


def test_numbers_read_from_yaml_strings_and_small_values_in_powers_of_ten():
    assert pt.num("1.5e-4") == "$1.5\\times 10^{-4}$"
    assert pt.num(65536) == "65{,}536"
    assert pt.num(0.33) == "0.33"


def test_collection_purposes_and_table(tmp_path):
    assert pt.collection_purpose("seeds2000_509ef6e", "mt2_s64_structds_tiles0064_s3") == "Main results"
    assert pt.collection_purpose("trained2000_fa99519", "mt2_t1_orig_hard_h64_s1") == "Original maps (check)"
    assert pt.collection_purpose("hist32", "mt2_s64_unstr_tiles0256_s1") == "Density sweep"
    assert pt.collection_purpose("hist32", "mt2_s64_unstr_regrow0250_s1") is None   # regrowth maps: recorded, not listed (26 Nov)
    assert pt.collection_purpose("probe_pilots", "pilot_m64_struct_tiles0063_s1") is None   # development, not listed
    with pytest.raises(SystemExit, match="no purpose"):
        pt.collection_purpose("somewhere_new", "mt2_s64_structds_tiles0064_s1")
    src = tmp_path / "c.csv"
    src.write_text("seeds2000_x,mt2_s64_structds_tiles0064_s1,2000,2400,32,8-16\n"
                   "u45_2000_x,mt2_s64_unstr_tiles0045_s1,2000,2400,32,8-16\n"
                   "trainlen_B_x,mt2_s64_structds_tiles0064_s1,25,800,32,8-16\n"
                   "trainlen_B_x,mt2_s64_structds_tiles0064_s1,2000,800,32,8-16\n"
                   "trainlen_B_s4_x,mt2_s64_structds_tiles0064_s4,2000,800,32,8-16\n"
                   "probe_pilots,pilot_m64_struct_tiles0063_s1,500,600,8,8-16\n")
    out = tmp_path / "t.tex"
    every = {(r.split(",")[0], r.split(",")[1], int(r.split(",")[2])) for r in src.read_text().split()}
    pt.write_collections(src, out, every)
    text = out.read_text()
    assert "Main results & s64, u45; seed 1 & 2{,}000 & 2{,}400 & 32 & 8, 16" in text
    assert "Over training & s64; seed 1 & 25, 2{,}000 & 800 & 32 & 8, 16" in text
    assert " & s64; seed 4 & 2{,}000 & 800 & 32 & 8, 16" in text          # recorded differently: its own row
    assert "pilot" not in text.split("\\endhead")[1]
    # only the collections behind a result; update 0 only where the behaviour along training reports it (s64, seeds 1-3)
    src.write_text(src.read_text() + "trainlen_B_x,mt2_s64_structds_tiles0064_s1,0,800,32,8-16\n"
                   "trainlen_u64_x,mt2_s64_unstr_tiles0064_s1,0,800,32,8-16\n"
                   "trainlen_u64_x,mt2_s64_unstr_tiles0064_s1,25,800,32,8-16\n")
    pt.write_collections(src, out, (every - {("trainlen_B_s4_x", "mt2_s64_structds_tiles0064_s4", 2000)})
                         | {("trainlen_B_x", "mt2_s64_structds_tiles0064_s1", 0),
                            ("trainlen_u64_x", "mt2_s64_unstr_tiles0064_s1", 0), ("trainlen_u64_x", "mt2_s64_unstr_tiles0064_s1", 25)})
    text = out.read_text()
    assert "seed 4" not in text and "Over training & s64; seed 1 & 0, 25, 2{,}000 &" in text
    assert "u64; seed 1 & 25 &" in text
    with pytest.raises(SystemExit, match="not in"):
        pt.write_collections(src, out, every | {("elsewhere", "mt2_s64_structds_tiles0064_s1", 2000)})
    bad = tmp_path / "bad.csv"
    bad.write_text("seeds2000_x,mt2_s64_structds_tiles0064_s1,2000\n")
    with pytest.raises(SystemExit, match="6 columns"):
        pt.write_collections(bad, out, every)


def test_describe_networks():
    assert pt.describe_networks({f"mt2_s64_structds_tiles{t:04d}_s1" for t in (16, 23, 32)}) == \
        "structured 16--32; seed 1"
    assert pt.describe_networks({f"mt2_s64_structds_tiles{t:04d}_s1" for t in (16, 45, 64)}
                                | {f"mt2_s64_unstr_tiles{t:04d}_s1" for t in (23, 128, 256)}) == \
        "s64, s45, s16, u256, u128, u23; seed 1"          # gaps: listed, not a range
    assert pt.describe_networks({"mt2_s64_structds_tiles0064_s1", "mt2_s64_structds_tiles0064_s2",
                                 "mt2_s64_unstr_tiles0045_s1"}) == "s64; seeds 1--2 / u45; seed 1"
    with pytest.raises(SystemExit, match="no description"):
        pt.describe_networks({"pilot_m64_struct_tiles0063_s1"})


def test_format_ages():
    assert pt.format_ages([8, 16, 32, 64, 128, 256]) == "8--256"
    assert pt.format_ages([8, 16, 24, 31, 32, 64, 128, 256]) == "8--256, 24, 31"
    assert pt.format_ages([8, 16, 24, 31, 64, 128, 256]) == "8, 16, 24, 31, 64, 128, 256"   # 32 missing: listed
    assert pt.format_ages([256]) == "256"


def test_unused_ages_left_out(tmp_path):
    src = tmp_path / "c.csv"
    src.write_text("seeds2000_x,mt2_s64_structds_tiles0064_s1,2000,2400,32,8-16-32-64-128-256\n"
                   "u45_2000_x,mt2_s64_unstr_tiles0045_s1,2000,2400,32,8-16-24-31-32-64-128-256-512\n")
    out = tmp_path / "t.tex"
    every = {("seeds2000_x", "mt2_s64_structds_tiles0064_s1", 2000), ("u45_2000_x", "mt2_s64_unstr_tiles0045_s1", 2000)}
    pt.write_collections(src, out, every)
    assert "Main results & s64, u45; seed 1 & 2{,}000 & 2{,}400 & 32 & 8--256" in out.read_text()
    src.write_text("seeds2000_x,mt2_s64_structds_tiles0064_s1,2000,2400,32,24-31\n")
    with pytest.raises(SystemExit, match="no fixed age"):
        pt.write_collections(src, out, every - {("u45_2000_x", "mt2_s64_unstr_tiles0045_s1", 2000)})


def _run(family, base, gen, tiles, regrowth=0.1, units=64, bptt=8, seeds="1: 5{,}000; 2--5: 2{,}000"):
    return {"family": family, "base": base, "generator": gen, "tiles": tiles, "regrowth": regrowth, "units": units,
            "bptt": bptt, "seeds": seeds}


def test_runs_table_one_row_per_family(tmp_path):
    rows = [_run("Density sweep", "mt2_s64_structds_tiles0064", "structured", 64),
            _run("Density sweep", "mt2_s64_unstr_tiles0045", "unstructured", 45),
            _run("Pilots (width and training horizon)", "pilot_m96_struct_bptt16", "structured", 150, bptt=16,
                 seeds="1: 5{,}000"),
            _run("Pilots (width and training horizon)", "pilot_m96_struct_tiles0150", "structured", 150,
                 seeds="1: 2{,}725")]
    out = tmp_path / "r.tex"
    pt.write_runs(rows, out)
    text = out.read_text()
    assert "Density sweep & structured 64; unstructured 45 & 64 & 8 & 1: 5{,}000; 2--5: 2{,}000" in text
    assert "BPTT 8 / BPTT 16 & 64 & 8 / 16 & 1: 2{,}725 / 5{,}000" in text   # pilots in PILOT_NAMES order
    rows[1]["units"] = 256
    with pytest.raises(SystemExit, match="differ in units"):
        pt.write_runs(rows, out)


def test_run_families_and_filtered_runs():
    fam = lambda run: [t for t, p, _ in pt.FAMILIES if re.fullmatch(rf"({p})_s\d", run)]
    assert fam("mt2_s64_structds_tiles0064_s1") == ["Study maps"]
    assert fam("mt2_s64_unstr_tiles0045_s3") == ["Study maps"]
    assert fam("mt2_s64_unstr_tiles0256_s1") == ["Density sweep"]
    assert fam("mt2_s64_structds_tiles0016_h256_s1") == ["Width (256 units)"]
    assert fam("mt2_s64_structds_tiles0064_early_s1") == []          # the onset runs are no longer a family
    for run in ("mt2_s64_structds_regrow0125_h256_s1", "mt2_s64_unstr_regrow2000_s1", "mt2_s64_unstr_tiles0016_h256_s1"):
        assert re.fullmatch(rf"({pt.FILTERED})_s\d", run) and fam(run) == []


def test_learning_rate_cell():
    train = {"anneal_lr": True, "learning_rate": 1.5e-4, "total_timesteps": 3_000_000_000, "batch_size": 65536}
    assert pt.lr_cell(train) == r"1.5 $\to$ 1.43 (2{,}000) / 1.34 (5{,}000) $\times10^{-4}$"
    with pytest.raises(SystemExit, match="anneal_lr"):
        pt.lr_cell({**train, "anneal_lr": False})
    with pytest.raises(SystemExit, match="before a checkpoint"):
        pt.lr_cell({**train, "total_timesteps": 65536 * 3000})
