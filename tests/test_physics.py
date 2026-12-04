"""Validate the analytical model against Balanis (4th ed.) Example 14.1.

Example 14.1: er = 2.2, h = 0.1588 cm, fr = 10 GHz
Published answer: W = 1.186 cm, eps_eff = 1.972, dL = 0.081 cm, L = 0.906 cm.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from physics import (classical_design, edge_input_resistance,  # noqa: E402
                     effective_permittivity, fringing_extension,
                     resonant_frequency)


def test_balanis_example_14_1():
    fr, er, h = 10e9, 2.2, 0.1588e-2
    W, L = classical_design(fr, er, h)
    ee = effective_permittivity(er, h, W)
    dL = fringing_extension(ee, h, W)
    assert abs(W * 100 - 1.186) < 0.002
    assert abs(ee - 1.972) < 0.002
    assert abs(dL * 100 - 0.081) < 0.001
    assert abs(L * 100 - 0.906) < 0.002
    # round trip: designed geometry must resonate at the target
    assert abs(resonant_frequency(W, L, h, er) - fr) / fr < 1e-9


def test_balanis_edge_resistance():
    # Balanis Example 14.3 (same patch): G1 = 0.00157 S, G12 = 6.1e-4 S, Rin ~ 228 ohm
    fr, er, h = 10e9, 2.2, 0.1588e-2
    W, L = classical_design(fr, er, h)
    R = edge_input_resistance(W, L, h, er)[0]
    assert 220.0 < R < 236.0


def test_monotonic_in_length():
    L = np.linspace(5e-3, 40e-3, 50)
    f = resonant_frequency(np.full_like(L, 30e-3), L, 1.6e-3, 4.4)
    assert np.all(np.diff(f) < 0)


if __name__ == "__main__":
    test_balanis_example_14_1()
    test_balanis_edge_resistance()
    test_monotonic_in_length()
    print("all physics tests passed")
