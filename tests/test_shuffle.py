"""Circular-shift null: offset bounds."""

from types import SimpleNamespace

import numpy as np

from sargolini_toolkit import cells


def test_offsets_respect_the_minimum_shift():
    """Every offset lies in [MIN_SHIFT_S, T - MIN_SHIFT_S] over 10,000 draws,
    and a session shorter than 2 * MIN_SHIFT_S + 1 s yields no offsets.
    """
    T = 600.0
    off = cells.shuffle_offsets(SimpleNamespace(duration_s=T), 10_000,
                                np.random.default_rng(1))
    assert off.size == 10_000
    assert off.min() >= cells.MIN_SHIFT_S
    assert off.max() <= T - cells.MIN_SHIFT_S

    short = SimpleNamespace(duration_s=2 * cells.MIN_SHIFT_S + 1.0)
    assert cells.shuffle_offsets(short, 100, np.random.default_rng(1)).size == 0
