"""Draft synthesizer for simulated effect-vs-time curves following a drug dose.

Each curve is a smooth difference of two exponentials (a Bateman-type function):
a fairly steep rise after dosing at t=0, a peak of specified height and latency,
then roughly exponential decay back toward baseline.

    effect(t) = baseline + height * f(t),  f(t) = (exp(-t/tau_d) - exp(-t/tau_r)) / norm

tau_r (rise) is solved numerically so the peak lands exactly at `peak_latency`,
and f is normalized so its maximum is exactly 1.
"""
import numpy as np
from scipy.optimize import brentq


def _peak_time(tau_r, tau_d):
    """Time of the maximum of exp(-t/tau_d) - exp(-t/tau_r)."""
    return tau_r * tau_d / (tau_d - tau_r) * np.log(tau_d / tau_r)


def unit_curve(t, peak_latency, decay_tau):
    """Curve that is 0 at t=0, peaks at 1 when t=peak_latency, and decays with ~decay_tau."""
    t = np.asarray(t, dtype=float)
    # Peak time rises monotonically with tau_r on (0, tau_d), so bracket and solve.
    tau_r = brentq(lambda r: _peak_time(r, decay_tau) - peak_latency,
                   1e-9 * decay_tau, decay_tau * (1 - 1e-9))
    f = np.exp(-t / decay_tau) - np.exp(-t / tau_r)
    f_peak = np.exp(-peak_latency / decay_tau) - np.exp(-peak_latency / tau_r)
    return f / f_peak


class DoseResponseSimulator:
    """Generate simulated effect-vs-time curves for a single dose.

    Parameters
    ----------
    peak_height : float
        Effect above baseline at the peak.
    peak_latency : float
        Time of the peak after dosing (must be < the time scale of decay_tau
        to look like a "steep" rise; requires peak_latency > 0).
    decay_tau : float
        Approximate exponential decay time constant of the falling phase.
    baseline : float
        Pre-dose / asymptotic effect level.
    t_max, n_points : time grid, from 0 to t_max inclusive.
    noise_sd : float
        SD of independent Gaussian measurement noise at each time point.
    height_cv, latency_cv, tau_cv : float
        Between-curve (e.g., between-subject) variability as coefficient of
        variation; each curve's parameters are drawn lognormally around the
        nominal values. 0 means all curves share identical parameters.
    seed : int or None
        Seed for reproducibility.
    """

    def __init__(self, peak_height=1.0, peak_latency=1.0, decay_tau=3.0,
                 baseline=0.0, t_max=24.0, n_points=100, noise_sd=0.05,
                 height_cv=0.0, latency_cv=0.0, tau_cv=0.0, seed=None):
        if peak_latency <= 0 or decay_tau <= 0:
            raise ValueError("peak_latency and decay_tau must be positive")
        self.peak_height = peak_height
        self.peak_latency = peak_latency
        self.decay_tau = decay_tau
        self.baseline = baseline
        self.t = np.linspace(0, t_max, n_points)
        self.noise_sd = noise_sd
        self.height_cv = height_cv
        self.latency_cv = latency_cv
        self.tau_cv = tau_cv
        self.rng = np.random.default_rng(seed)

    def _jitter(self, nominal, cv):
        """Lognormal draw with mean `nominal` and coefficient of variation `cv`."""
        if cv == 0:
            return nominal
        sigma2 = np.log(1 + cv ** 2)
        return nominal * np.exp(self.rng.normal(-sigma2 / 2, np.sqrt(sigma2)))

    def clean_curve(self, height=None, latency=None, tau=None):
        """Noise-free curve for the given (or nominal) parameters."""
        height = self.peak_height if height is None else height
        latency = self.peak_latency if latency is None else latency
        tau = self.decay_tau if tau is None else tau
        # The rise must be faster than the decay, so the peak must come before tau.
        latency = min(latency, 0.95 * tau)
        return self.baseline + height * unit_curve(self.t, latency, tau)

    def generate(self, n_curves=1):
        """Return (t, effects, params).

        effects : array (n_curves, n_points)
        params  : array (n_curves, 3) of the true [height, latency, tau] per curve
        """
        effects = np.empty((n_curves, len(self.t)))
        params = np.empty((n_curves, 3))
        for i in range(n_curves):
            h = self._jitter(self.peak_height, self.height_cv)
            lat = self._jitter(self.peak_latency, self.latency_cv)
            tau = self._jitter(self.decay_tau, self.tau_cv)
            params[i] = h, lat, tau
            effects[i] = self.clean_curve(h, lat, tau)
        effects += self.rng.normal(0, self.noise_sd, effects.shape)
        return self.t, effects, params


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    sim = DoseResponseSimulator(peak_height=10, peak_latency=1.5, decay_tau=4,
                                baseline=1, noise_sd=0.3,
                                height_cv=0.2, latency_cv=0.15, tau_cv=0.2, seed=1)
    t, y, p = sim.generate(8)
    plt.plot(t, y.T, alpha=0.7)
    plt.plot(t, sim.clean_curve(), "k--", lw=2, label="nominal")
    plt.xlabel("Time after dose (h)")
    plt.ylabel("Effect")
    plt.legend()
    plt.show()
