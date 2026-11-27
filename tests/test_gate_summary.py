import importlib.util
import os

import pytest

HERE = os.path.dirname(__file__)
spec = importlib.util.spec_from_file_location("gate_summary",
                                              os.path.join(HERE, "..", "scripts", "analysis", "gate_summary.py"))
gs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gs)


def output(run="mt2_test_s1", end=True, drop=None):
    """A gate_pathway.py output in its printed layout (numbers made up)."""
    lines = [f"{run}: 3000 states, hidden 64, move subspace rank 4",
             "1. how much each gate listens to the observation against its own recurrence",
             "   gate            sd from x     sd from h     x / h"]
    for k, g in enumerate(gs.GATES):
        lines.append(f"   {g:<11} {7.0 + k:13.3f} {0.7:13.3f} {(7.0 + k) / 0.7:9.2f}")
    lines.append("   a direction unrelated to the move head would score 0.236 [0.088, 0.408] on 'in move'")
    for b, (lo, hi) in zip(gs.BODY, ((20, 96), (0, 88), (30, 100))):
        if b == drop:
            continue
        lines += [f"   {b}: {lo} -> {hi}   ||dx|| 30.0",
                  "   route                     d(pre-act)   vs its sd    per unit      ||dh||     in move",
                  "   all four gates                     -           -           -      3.0000       0.310"]
        for k, g in enumerate(gs.GATES):
            lines.append(f"   {g + ' gate only':<24} {50.0 + k:11.3f} {6.0 + k:11.2f} {0.8 + k / 10:11.2f} {1.0:11.4f} {0.25:11.3f}")
        lines.append("   move logits: mean |change| 1.5000 over the five moves, spread across moves 1.7")
    if end:
        lines.append("end=2026-10-08T16:29:40+02:00")
    return "\n".join(lines) + "\n"


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def test_parse_reads_every_section(tmp_path):
    listen, routes, band = gs.parse(write(tmp_path, "gates_mt2_test_s1_002000.txt", output()))
    assert [r["gate"] for r in listen] == gs.GATES and listen[3]["x_over_h"] == pytest.approx(10.0 / 0.7, abs=0.01)
    assert band == (0.236, 0.088, 0.408)
    water = [r for r in routes if r["body"] == "water"]
    assert len(routes) == 15 and water[0]["route"] == "all" and water[0]["in_move"] == 0.31
    assert water[1]["vs_sd"] == 6.0 and water[1]["per_unit"] == 0.8 and water[2]["per_unit"] == 0.9 and water[1]["low"] == 20 and water[1]["high"] == 96
    assert all(r["update"] == 2000 for r in routes)


def test_unfinished_job_stops(tmp_path):
    with pytest.raises(SystemExit, match="did not finish"):
        gs.parse(write(tmp_path, "gates_mt2_test_s1_002000.txt", output(end=False)))


def test_missing_body_section_stops(tmp_path):
    with pytest.raises(SystemExit, match="lacks hp"):
        gs.parse(write(tmp_path, "gates_mt2_test_s1_002000.txt", output(drop="hp")))


def test_file_name_needs_the_update(tmp_path):
    with pytest.raises(SystemExit, match="6-digit update"):
        gs.parse(write(tmp_path, "gates_mt2_test_s1.txt", output()))


def test_main_prints_ranges_and_writes_csv(tmp_path, capsys):
    a = write(tmp_path, "gates_mt2_test_s1_002000.txt", output("mt2_test_s1"))
    b = write(tmp_path, "gates_mt2_test_s2_002000.txt", output("mt2_test_s2"))
    out = str(tmp_path / "gates.csv")
    gs.main([a, b, "--csv", out])
    text = capsys.readouterr().out
    assert "water (20 -> 96): every gate 0.80-1.10 sd per unit" in text
    assert "routes inside the chance band: 30 of 30" in text
    assert open(out).read().count("\n") == 31


def test_repeated_run_stops(tmp_path):
    a = write(tmp_path, "gates_a_002000.txt", output("mt2_test_s1"))
    b = write(tmp_path, "gates_b_002000.txt", output("mt2_test_s1"))
    with pytest.raises(SystemExit, match="twice"):
        gs.main([a, b])
