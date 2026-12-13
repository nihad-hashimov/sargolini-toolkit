"""Front/back LED resolution on a synthetic trajectory."""

import numpy as np

from conftest import forward_path
from sargolini_toolkit import data_io


def test_flipped_leds_are_detected_and_corrected(write_session):
    """A rat moving forwards for 600 s, with LED 1 placed 3 cm behind the body
    and LED 2 3 cm in front. The loader must report the LEDs as flipped and
    return head direction equal to the true heading.
    """
    t, x, y, heading = forward_path(600.0)
    x1, y1 = x - 3 * np.cos(heading), y - 3 * np.sin(heading)      # behind
    x2, y2 = x + 3 * np.cos(heading), y + 3 * np.sin(heading)      # in front
    folder = write_session("R-S", t, x1, y1, x2, y2,
                           {"t1c1": np.linspace(1, 599, 500)})

    rec = data_io.load_session(data_io.inventory(folder)["r-s"], "r-s")

    assert rec.led_flipped is True
    assert rec.led_margin >= 0.9
    moving = np.isfinite(rec.speed) & (rec.speed > 5.0)
    err = (rec.hd[moving] - np.degrees(heading[moving]) + 180.0) % 360.0 - 180.0
    assert np.median(np.abs(err)) <= 2.0
