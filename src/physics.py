"""
Analytical model of a rectangular microstrip patch antenna (dominant TM010 mode).

All closed-form expressions follow the transmission-line (TL) model as given in
C. A. Balanis, "Antenna Theory: Analysis and Design", 4th ed., Wiley, 2016, Ch. 14,
with the fringing-length correction of Hammerstad (1975) and the bandwidth
approximation of Jackson & Alexopoulos (1991).

Units: lengths in metres, frequency in hertz, resistance in ohms.
This module is the "simulator" that produces ground-truth labels for the ML study.
"""
from __future__ import annotations

import numpy as np
from scipy import integrate
from scipy.special import j0, sici

C0 = 299_792_458.0          # speed of light (m/s)
ETA0 = 376.730313668        # free-space impedance (ohm)


# ---------------------------------------------------------------------------
# Forward model
# ---------------------------------------------------------------------------
def effective_permittivity(er, h, W):
    """Hammerstad effective permittivity of a wide microstrip (W/h > 1)."""
    er, h, W = map(np.asarray, (er, h, W))
    return (er + 1.0) / 2.0 + (er - 1.0) / 2.0 * (1.0 + 12.0 * h / W) ** -0.5


def fringing_extension(er_eff, h, W):
    """Length extension dL caused by fringing fields at each radiating edge."""
    num = (er_eff + 0.3) * (W / h + 0.264)
    den = (er_eff - 0.258) * (W / h + 0.8)
    return 0.412 * h * num / den


def resonant_frequency(W, L, h, er):
    """Resonant frequency (Hz) of the TM010 mode including fringing."""
    W, L, h, er = map(np.asarray, (W, L, h, er))
    ee = effective_permittivity(er, h, W)
    dL = fringing_extension(ee, h, W)
    return C0 / (2.0 * (L + 2.0 * dL) * np.sqrt(ee))


def fractional_bandwidth(W, L, h, er, f=None):
    """
    Approximate impedance bandwidth (VSWR < 2) as a fraction, after
    Jackson & Alexopoulos (1991): BW ~ 3.77 (er-1)/er^2 (W/L)(h/lambda0).
    Valid for electrically thin substrates (h/lambda0 << 1).
    """
    if f is None:
        f = resonant_frequency(W, L, h, er)
    lam0 = C0 / f
    return 3.77 * (er - 1.0) / er**2 * (W / L) * (h / lam0)


def _slot_conductance(W, k0):
    """Self conductance G1 of one radiating slot (Balanis Eq. 14-17 integral form)."""
    X = k0 * W
    # I1 = -2 + cos(X) + X Si(X) + sin(X)/X
    si, _ = sici(X)
    I1 = -2.0 + np.cos(X) + X * si + np.sin(X) / X
    return I1 / (120.0 * np.pi**2)


def _mutual_conductance(W, Leff, k0):
    """Mutual conductance G12 between the two slots (Balanis Eq. 14-18a)."""
    def integrand(th):
        s = np.sin(th)
        return (np.sin(k0 * W / 2.0 * np.cos(th)) / np.cos(th)) ** 2 * j0(k0 * Leff * s) * s**3

    val, _ = integrate.quad(integrand, 0.0, np.pi, limit=200, points=[np.pi / 2])
    return val / (120.0 * np.pi**2)


def edge_input_resistance(W, L, h, er, f=None):
    """Input resistance (ohm) at the radiating edge: Rin = 1 / (2 (G1 + G12))."""
    W, L, h, er = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (W, L, h, er))
    if f is None:
        f = resonant_frequency(W, L, h, er)
    f = np.atleast_1d(f)
    out = np.empty_like(W)
    for i in range(W.size):
        k0 = 2.0 * np.pi * f[i] / C0
        g1 = _slot_conductance(W[i], k0)
        # Balanis evaluates the slot separation with the physical length L
        g12 = _mutual_conductance(W[i], L[i], k0)
        out[i] = 1.0 / (2.0 * (g1 + g12))
    return out


def inset_depth_for(R_target, Rin_edge, L):
    """Inset-feed depth y0 that transforms Rin_edge to R_target: R = Rin cos^2(pi y0 / L)."""
    ratio = np.clip(R_target / Rin_edge, 0.0, 1.0)
    return L / np.pi * np.arccos(np.sqrt(ratio))


# ---------------------------------------------------------------------------
# Classical (textbook) synthesis: the non-ML baseline for inverse design
# ---------------------------------------------------------------------------
def classical_design(fr, er, h):
    """Balanis design procedure: returns (W, L) for a target fr, er, h."""
    fr, er, h = map(np.asarray, (fr, er, h))
    W = C0 / (2.0 * fr) * np.sqrt(2.0 / (er + 1.0))
    ee = effective_permittivity(er, h, W)
    dL = fringing_extension(ee, h, W)
    L = C0 / (2.0 * fr * np.sqrt(ee)) - 2.0 * dL
    return W, L
