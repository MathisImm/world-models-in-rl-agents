"""`vitals` is an unlabelled array: food is column 1 and water is column 2, and swapping them would silently
report the eat rate as the drink rate. That is the only way this script can be wrong without looking wrong."""
import importlib.util
import pathlib

import numpy as np
import torch

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "density_behaviour.py"
_spec = importlib.util.spec_from_file_location("density_behaviour", _path)
db = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(db)


def test_a_drink_is_read_from_the_water_column_and_a_meal_from_the_food_one(tmp_path):
    agents = {0: [[50, 60, 80], [50, 59, 95]],       # water rose: drank
              1: [[50, 60, 80], [50, 95, 79]],       # food rose: ate
              2: [[50, 60, 99], [50, 59, 70]]}       # started full and only drained: neither
    torch.save({"meta": {"episode": 0},
                "agents": {a: {"vitals": np.asarray(v, dtype=float)} for a, v in agents.items()}},
               tmp_path / "episode_000000.pt")
    d = db.lives(str(tmp_path)).set_index("agent")
    assert bool(d.loc[0, "drank"]) and not bool(d.loc[0, "ate"])
    assert bool(d.loc[1, "ate"]) and not bool(d.loc[1, "drank"])
    assert not bool(d.loc[2, "drank"]) and not bool(d.loc[2, "ate"])
