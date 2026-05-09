"""The carryover primitive is reused by both the generator and the model,
so the math has to be unambiguous. A unit impulse must decay as a clean
geometric series."""
from __future__ import annotations

import numpy as np

from src.datasource import apply_carryover


def test_unit_impulse_decays_geometrically():
    out = apply_carryover(np.array([1, 0, 0, 0, 0], dtype=float), decay=0.5)
    expected = np.array([1.0, 0.5, 0.25, 0.125, 0.0625])
    np.testing.assert_allclose(out, expected)
