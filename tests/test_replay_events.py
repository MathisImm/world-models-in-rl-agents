import numpy as np
import pandas as pd
import pytest

from rlmt_repro.replay_events import agreed


def test_a_replayed_run_keeps_the_events_that_agreed_and_others_stay_whole():
    replayed = pd.DataFrame({"arm": ["treated", "noop", "food", "noop"], "replay_prefix_ok": [1, 0, 1, 1]})
    assert agreed(replayed, "r").arm.tolist() == ["treated", "food", "noop"]
    plain = pd.DataFrame({"arm": ["treated", "noop"], "replay_prefix_ok": [np.nan, np.nan]})   # no --replay: blank
    assert len(agreed(plain, "p")) == 2
    with pytest.raises(SystemExit, match="blank for 1 of 2"):
        agreed(pd.DataFrame({"replay_prefix_ok": [1, np.nan]}), "m")
    with pytest.raises(SystemExit, match="no replay_prefix_ok"):
        agreed(pd.DataFrame({"arm": ["noop"]}), "old")
