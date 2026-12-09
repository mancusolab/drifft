"""Validate the rationally generated lattice and angular corrections."""

import numpy as np
import pytest
from scipy.special import eval_hermitenorm, ndtr
from scipy.stats import binom

from drifft._backend._angular import angular_coefficients


def test_first_two_angular_polynomials():
    """Recover the explicit angular polynomials including the second-order lattice term."""
    z = np.array([-2.1, -0.1, 0.3, 1.4])
    c = np.array([-0.3, -1.7, 0.0, 2.3])
    terms = angular_coefficients(2)
    first, second = (
        sum(
            coefficient * c**d * eval_hermitenorm(k, z)
            for n, d, k, coefficient in terms
            if n == order
        )
        for order in (1, 2)
    )
    np.testing.assert_allclose(first, c * (z**2 + 2) / 6, atol=2e-15, rtol=0)
    expected = -z / 72 * (c**2 * (z**4 + 8 * z**2 + 12) + 6 * z**2 + 6)
    np.testing.assert_allclose(second, expected, atol=2e-15, rtol=0)


@pytest.mark.parametrize(
    "order, tolerance", [(2, 7e-6), (6, 2e-11), (12, 4e-14), (16, 4e-14)]
)
def test_angular_cdf_at_interior_and_core_edge(order, tolerance):
    """Compare CDF values at integer cutoffs against the full binomial law."""
    copies = 64_000
    p = np.array([128, 32000, 60000]) / copies
    k = np.rint(
        copies * p + np.array([-0.74, 1.37, 1.83]) * np.sqrt(copies * p * (1 - p))
    )
    z = (
        2
        * np.sqrt(copies)
        * (np.arcsin(np.sqrt((k - 0.5) / copies)) - np.arcsin(np.sqrt(p)))
    )
    c = (1 - 2 * p) / (2 * np.sqrt(p * (1 - p)))
    correction = sum(
        coefficient * copies ** (-n / 2) * c**d * eval_hermitenorm(h, z)
        for n, d, h, coefficient in angular_coefficients(order)
    )
    cdf = ndtr(z) + np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi) * correction
    np.testing.assert_allclose(cdf, binom.cdf(k - 1, copies, p), atol=tolerance, rtol=0)
