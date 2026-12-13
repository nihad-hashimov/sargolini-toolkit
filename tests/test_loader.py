"""`data_io` on a synthetic session-family recording."""

import numpy as np

from conftest import forward_path
from sargolini_toolkit import data_io


def test_session_family_is_paired_with_its_position_file(write_session):
    """A `_POS.mat` and two cell files, one with an upper-case and one with a
    lower-case tetrode tag, come back as one session with both cells. The
    loader returns the spike times unchanged, the LED midpoint as position,
    and head direction as available.
    """
    t, x, y, heading = forward_path(60.0)
    x1, y1 = x + 3 * np.cos(heading), y + 3 * np.sin(heading)
    x2, y2 = x - 3 * np.cos(heading), y - 3 * np.sin(heading)
    rng = np.random.default_rng(1)
    spikes = {"T1C1": np.sort(rng.uniform(0, 60, 300)),
              "t2c1": np.sort(rng.uniform(0, 60, 200))}
    folder = write_session("R-S", t, x1, y1, x2, y2, spikes)

    sessions = data_io.inventory(folder)
    assert list(sessions) == ["r-s"]
    entry = sessions["r-s"]
    assert entry["pos"] is not None
    assert entry["self_contained"] is False
    assert sorted(entry["cells"]) == ["t1c1", "t2c1"]

    rec = data_io.load_session(entry, "r-s")
    assert rec.has_hd
    np.testing.assert_allclose(rec.spikes["t1c1"], spikes["T1C1"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(rec.spikes["t2c1"], spikes["t2c1"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(rec.x, 0.5 * (x1 + x2), rtol=0, atol=1e-12)
    np.testing.assert_allclose(rec.y, 0.5 * (y1 + y2), rtol=0, atol=1e-12)
