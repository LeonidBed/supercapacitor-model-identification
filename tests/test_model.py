import csv
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.integrate import quad
from src.supercapacitor import (Parameters, REFERENCE, capacitance, resistance,
                                regular_kernel, impedance, step, pulse)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import robust_identification as ri
import nlls_benchmark as nb


class ModelTests(unittest.TestCase):
    def test_parameter_domain(self):
        with self.assertRaises(ValueError):
            Parameters(0.2, 0, 1, 1, 1, 1)
        with self.assertRaises(ValueError):
            regular_kernel(0)

    def test_step_limits_and_monotonicity(self):
        p = REFERENCE
        self.assertAlmostEqual(float(resistance(0)), p.R0)
        self.assertAlmostEqual(float(capacitance(0)), p.C0)
        self.assertAlmostEqual(float(capacitance(1e6)), p.C_inf, places=9)
        t = np.geomspace(.001, 1e4, 1000)
        self.assertTrue(np.all(np.diff(resistance(t)) > 0))
        self.assertTrue(np.all(np.diff(capacitance(t)) >= 0))
        self.assertTrue(np.all(np.diff(regular_kernel(t)) < 0))

    def test_step_derivative(self):
        t = np.geomspace(.01, 1000, 20)
        h = t * 1e-5
        numerical = (step(t + h) - step(t - h)) / (2*h)
        np.testing.assert_allclose(numerical, regular_kernel(t), rtol=2e-7, atol=1e-10)

    def test_laplace(self):
        for s in [0.01, 0.3, 2.0]:
            # t=x^2 removes the integrable t^(-1/2) singularity.
            value, _ = quad(lambda x: 2*x*regular_kernel(x*x)*np.exp(-s*x*x),
                            0, np.inf, epsabs=1e-9)
            self.assertAlmostEqual(value + REFERENCE.R0, impedance(s).real, places=7)

    def test_pulse(self):
        p = REFERENCE
        self.assertEqual(float(pulse(-1, .1, 20)), 0)
        self.assertAlmostEqual(float(pulse(0, .1, 20)), .1*p.R0)
        self.assertAlmostEqual(float(pulse(1e10, .1, 20)), .1*20/p.C_inf, places=6)

    def test_preserved_forward_and_integral_code(self):
        t = np.geomspace(.001, 1000, 100)
        np.testing.assert_allclose(step(t), ri.G(t, ri.REF), rtol=1e-13)
        yp, yl, jump, variance, oracle = ri.generate(ri.REF, 0)
        # A small subset of the deterministic noiseless trials.
        result = ri.run(yp[:2], yl[:2], jump[:2], np.zeros(2), "raw", passes=3)[3]
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(result[0], ri.REF, rtol=.025)

    def test_nlls_comparator(self):
        y = nb.signal(ri.REF)
        q = nb.fit(y, .0001, nb.nominal)
        self.assertTrue(nb.valid(q))
        np.testing.assert_allclose(q["p"], ri.REF, rtol=1e-5, atol=1e-8)

    def test_paired_data(self):
        with (ROOT / "data/nlls_replicates.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 4500)
        keys = {(x["scenario"], x["noise_mV"], x["replicate"]) for x in rows}
        self.assertEqual(len(keys), 900)
        self.assertEqual(len({x["method"] for x in rows}), 5)


if __name__ == "__main__":
    unittest.main()
