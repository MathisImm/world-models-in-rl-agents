import importlib.util
import pathlib

import pandas as pd
import pytest

_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "analysis" / "claims.py"
_spec = importlib.util.spec_from_file_location("claims_for_readout_pool", _path)
claims = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(claims)

REL = "appendix/act2/a_readout_pool/raw/readout_pool_agreement_a64ef20/readout_pool_agreement.csv"


def _write(root, pairs, target="past_offset_8"):
    path = root / REL
    path.parent.mkdir(parents=True)
    rows = [{"pair": p, "target": target, "cos1": 1.0, "cos2": 0.996 + 0.0004 * i, "seen_1": 0.95, "seen_2": 1.04,
             "seen_rev_1": 1.0, "seen_rev_2": 0.99} for i, p in enumerate(pairs)]
    pd.DataFrame(rows).to_csv(path, index=False)
    claims._csv.cache_clear()
    return str(root)


def test_the_nine_pairs_give_both_claims(tmp_path):
    r = _write(tmp_path, sorted(claims.READOUT_POOL_PAIRS))
    assert claims.CLAIMS["s.readout.pool.cos"][2](r) == pytest.approx([0.996, 1.0])
    assert claims.CLAIMS["s.readout.pool.seen"][2](r) == pytest.approx([95.0, 104.0])


def test_a_missing_pair_stops(tmp_path):
    r = _write(tmp_path, sorted(claims.READOUT_POOL_PAIRS)[:-1])
    with pytest.raises(ValueError, match="nine pairs"):
        claims._readout_pool(r)


def test_another_target_stops(tmp_path):
    r = _write(tmp_path, sorted(claims.READOUT_POOL_PAIRS), target="home_water")
    with pytest.raises(ValueError, match="nine pairs"):
        claims._readout_pool(r)
