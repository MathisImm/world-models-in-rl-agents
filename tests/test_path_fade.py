"""path_fade.py on rows with a known answer: walkers that keep going under alpha = 0 and turn back onto their own trail
under alpha = 1 must show forward falling and onto_trail rising with alpha."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "path_fade.py"
_spec = importlib.util.spec_from_file_location("path_fade", _path)
pf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pf)


def _rows(rng, n_episodes=60):
    rows = []
    arms = ["fade_000", "fade_025", "fade_050", "fade_075", "fade_100", "blind", "scramble"]
    for ep in range(n_episodes):
        for arm in arms:
            alpha = 0.0 if arm in ("blind",) else (1.0 if arm == "scramble" else pf.nec.alpha_of(arm))
            row = {"run": "synthetic", "experiment": "fade", "edit_target": "past_offset_8", "fade_hold": "relative",
                   "need": "fed", "arm": arm, "episode": ep, "own_dr": 0.0, "own_dc": -8.0,   # came from the west
                   "injected_dr": 8.0 if arm == "scramble" else 0.0, "injected_dc": 0.0 if arm == "scramble" else -8.0}
            for j in range(1, 17):
                row[f"back_dr_{j}"], row[f"back_dc_{j}"] = 0.0, -float(j)                   # its trail, due west
            turn_back = rng.random() < alpha
            r, c = 0, 0
            for j in range(1, 17):
                if arm == "scramble":
                    r -= 1                                   # heads away from the installed past (north)
                elif turn_back:
                    c -= 1                                   # back west, onto its own trail
                else:
                    c += 1                                   # carries on east
                row[f"dr_{j}"], row[f"dc_{j}"] = float(r), float(c)
            rows.append(row)
    return pd.DataFrame(rows)


def test_forward_falls_and_trail_reentry_rises_with_alpha_and_scramble_turns_the_agent():
    rng = np.random.default_rng(0)
    out = pd.DataFrame(pf.summarise(_rows(rng), [8], np.random.default_rng(1), "synthetic"))
    slope = out[(out.arm == "slope on alpha")].set_index("metric")
    assert slope.loc["forward", "ci_high"] < 0 and slope.loc["onto_trail", "ci_low"] > 0
    turn = out[(out.metric == "turn_toward_installed") & (out.arm == "scramble")].value.iloc[0]
    assert turn > 0.9                                         # it heads where the rotated trace points
    blind = out[(out.metric == "forward") & (out.arm == "blind - fade_000")]
    assert abs(blind.value.iloc[0]) < 0.2
