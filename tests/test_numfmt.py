"""numfmt rounds half-up on the decimal form, as the claim check does, and formats signs and zeros the same way."""
import importlib.util
import pathlib

import pytest


def _load(name):
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_ties_round_up_on_the_decimal_form_not_the_binary_value():
    nf = _load("numfmt")
    assert nf.fmt(0.125, 2) == "0.13" and f"{0.125:.2f}" == "0.12"     # Python's own formatting rounds to even
    assert nf.fmt(2.675, 2) == "2.68" and f"{2.675:.2f}" == "2.67"     # 2.675 is 2.67499... in binary
    assert nf.fmt(-0.125, 2) == "$-$0.13" and nf.fmt(-0.125, 2, tex=False) == "-0.13"


def test_signs_zeros_and_leading_zeros():
    nf = _load("numfmt")
    assert nf.fmt(0.037, 3, sign=True, leading_zero=False) == "+.037"
    assert nf.fmt(-0.0234, 3, leading_zero=False) == "$-$.023"
    assert nf.fmt(-0.004, 2) == "0.00" and nf.fmt(-0.004, 2, sign=True) == "+0.00"   # no minus on a rounded zero
    assert nf.fmt(41.5, 0) == "42" and nf.fmt(13.25, 1) == "13.3"
    with pytest.raises(ValueError):
        nf.fmt(float("nan"), 2)


def test_the_claim_check_rounds_the_same_way():
    nf, cc = _load("numfmt"), _load("check_claims")
    for v in (0.125, 2.675, -0.135, 0.7149, 13.81, 0.045):
        for p in (0, 1, 2, 3):
            assert cc.rounded(v, p) == float(nf.rounded(v, p))
