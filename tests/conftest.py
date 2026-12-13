"""Synthetic session-family recordings, written to a temporary folder.

No real recording is used or shipped: each test builds its own `.mat` files
with `scipy.io.savemat`, in the layout of the archive's session family
(`<session>_POS.mat` plus cell files holding only `cellTS`).
"""

import numpy as np
import pytest
import scipy.io as sio

FS = 50.0                                   # tracking rate, Hz


def forward_path(duration_s, seed=0):
    """Body position and heading for a rat that always moves forwards.

    Speed 10-40 cm/s, heading turning smoothly, so the direction of motion
    equals the heading at every sample.
    """
    t = np.arange(0.0, duration_s, 1.0 / FS)
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi)
    speed = 25.0 + 15.0 * np.sin(2 * np.pi * t / 30.0 + phase)        # cm/s
    heading = 0.3 * t + 1.5 * np.sin(2 * np.pi * t / 47.0)              # rad
    x = np.cumsum(speed * np.cos(heading)) / FS
    y = np.cumsum(speed * np.sin(heading)) / FS
    return t, x, y, heading


@pytest.fixture
def write_session(tmp_path):
    """Write `<key>_POS.mat` and one cell file per spike train; return the folder."""
    def write(key, t, x1, y1, x2, y2, cells):
        sio.savemat(tmp_path / f"{key}_POS.mat",
                    {"post": t, "posx": x1, "posy": y1,
                     "posx2": x2, "posy2": y2})
        for name, ts in cells.items():
            sio.savemat(tmp_path / f"{key}_{name}.mat", {"cellTS": ts})
        return tmp_path
    return write
