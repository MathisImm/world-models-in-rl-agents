import importlib.util
import os
import pathlib

import pytest

FIG = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "figures"
spec = importlib.util.spec_from_file_location("preview", FIG / "preview.py")
preview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preview)


def test_every_figure_has_its_drawing_script():
    for name, (script, folder, _) in preview.FIGURES.items():
        assert (FIG / script).is_file(), name


def test_crop_takes_fractions_of_the_page():
    assert preview.parse_crop("0.55,0,1,0.52") == (0.55, 0.0, 1.0, 0.52)
    for bad in ("0.5,0,0.4,1", "0,0,1", "0,0,1.2,1"):
        with pytest.raises(SystemExit):
            preview.parse_crop(bad)
