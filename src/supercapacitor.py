"""Six-parameter linear supercapacitor model (SI units, zero initial memory).

The regular kernel is not the complete impulse response: the latter also
contains the distribution R0*delta(t). R(t) and C(t) are step characteristics,
not time-varying circuit elements for arbitrary excitation.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import erfcx


@dataclass(frozen=True)
class Parameters:
    R0: float
    delta_R: float
    tau_R: float
    C0: float
    delta_C: float
    tau_C: float

    def __post_init__(self):
        p = np.array([self.R0, self.delta_R, self.tau_R,
                      self.C0, self.delta_C, self.tau_C], dtype=float)
        if not np.all(np.isfinite(p)) or p[0] < 0 or np.any(p[1:] <= 0):
            raise ValueError("Require R0 >= 0 and all other parameters > 0.")

    @property
    def C_inf(self):
        return self.C0 + self.delta_C

    @property
    def k_inf(self):
        return 1 / self.C_inf

    @property
    def k_delta(self):
        return self.delta_C / (self.C0 * self.C_inf)

    @property
    def lam(self):
        return self.C_inf / (self.C0 * self.tau_C)


# Fixed nominal benchmark; not an independently identified physical sample.
REFERENCE = Parameters(0.059801, 0.043969, 3.881, 7.571, 2.779, 507.79)


def _time(t, strictly_positive=False):
    t = np.asarray(t, dtype=float)
    if not np.all(np.isfinite(t)) or np.any(t < 0) or (strictly_positive and np.any(t == 0)):
        raise ValueError("Require finite positive times." if strictly_positive
                         else "Require finite nonnegative times.")
    return t


def impedance(s, p=REFERENCE):
    """Laplace-domain impedance on the open right half-plane."""
    s = np.asarray(s, dtype=complex)
    if not np.all(np.isfinite(s)) or np.any(s.real <= 0):
        raise ValueError("Require Re(s) > 0.")
    return (p.R0 + p.delta_R / (1 + np.sqrt(p.tau_R * s))
            + p.k_inf / s + p.k_delta / (s + p.lam))


def resistance(t, p=REFERENCE):
    """Resistive unit-step response (ohm), including R0 at t=0+."""
    t = _time(t)
    return p.R0 + p.delta_R * (1 - erfcx(np.sqrt(t / p.tau_R)))


def capacitance(t, p=REFERENCE):
    """Differential capacitance of the capacitive branch (farad)."""
    t = _time(t)
    return 1 / (p.k_inf + p.k_delta * np.exp(-p.lam * t))


def capacitive_step(t, p=REFERENCE):
    """Integral of z_C (ohm); response of the capacitive branch to a unit step."""
    t = _time(t)
    return p.k_inf * t + p.k_delta * (-np.expm1(-p.lam * t)) / p.lam


def regular_kernel(t, p=REFERENCE):
    """z_reg(t) (ohm/s), t>0. The R0*delta(t) term is excluded.

    Use a large-argument expansion to avoid cancellation of 1/(sqrt(pi)*x)
    and erfcx(x). At x>=50 the omitted relative term is about 1e-12.
    """
    t = _time(t, strictly_positive=True)
    x = np.sqrt(t / p.tau_R)
    inv = 1 / x
    d = inv / np.sqrt(np.pi) - erfcx(x)
    # erfcx ~ (1 - 1/(2*x^2) + 3/(4*x^4) - ...)/(sqrt(pi)*x)
    q = inv * inv
    approx = inv * q / (2 * np.sqrt(np.pi)) * (1 - 1.5*q + 3.75*q*q - 13.125*q**3)
    d = np.where(x >= 50, approx, d)
    return p.delta_R / p.tau_R * d + p.k_inf + p.k_delta * np.exp(-p.lam * t)


def step(t, p=REFERENCE):
    """Causal unit-current step response G(t), with right-continuous switch."""
    t = np.asarray(t, dtype=float)
    if not np.all(np.isfinite(t)):
        raise ValueError("Require finite times.")
    x = np.maximum(t, 0)
    return np.where(t >= 0, resistance(x, p) + capacitive_step(x, p), 0.0)


def pulse(t, I, T, p=REFERENCE):
    """Voltage increment (V) for a rectangular current pulse I (A), duration T (s)."""
    if not np.isfinite(I) or not np.isfinite(T) or T <= 0:
        raise ValueError("Require finite current and positive finite duration.")
    t = np.asarray(t, dtype=float)
    return I * (step(t, p) - step(t - T, p))
