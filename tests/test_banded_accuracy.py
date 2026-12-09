"""Separate representative-group error, binomial tail loss, and power error."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import binom

import drifft
from drifft._backend._hard_banded import HardBanded

jax.config.update("jax_enable_x64", True)


def test_neutral_group_moments_and_refinement():
    """Measure source-row substitution using known neutral mean and heterozygosity."""
    copies = 96
    counts = jnp.arange(copies + 1, dtype=jnp.float64)
    frequency = counts / copies
    statistic = jnp.stack((frequency, 2 * frequency * (1 - frequency)))
    exact = jax.vmap(
        drifft.Transition(drifft.Dense(copies // 2), drifft.Neutral()).expect
    )(statistic)
    np.testing.assert_allclose(exact[0], frequency, atol=5e-14, rtol=0)
    np.testing.assert_allclose(
        exact[1], statistic[1] * (1 - 1 / copies), atol=5e-14, rtol=0
    )

    def compare(corner, resolution):
        backend = HardBanded(copies // 2, corner_size=corner, resolution=resolution)
        actual = jax.vmap(drifft.Transition(backend, drifft.Neutral()).expect)(
            statistic
        )
        represented = np.asarray(backend.representatives[backend.membership])
        np.testing.assert_allclose(actual, exact[:, represented], atol=2e-12, rtol=0)
        return np.abs(np.asarray(actual - exact))

    coarse = compare(2, 1.5)
    fine = compare(2, 0.1)
    larger_corners = compare(16, 1.5)
    assert coarse[0].max() > 1 / copies
    assert fine.max() < 2e-12
    assert coarse[:, :16].max() > 1e-3
    assert larger_corners[:, :16].max() < 2e-12
    assert larger_corners[:, -16:].max() < 2e-12


def test_unconditional_tail_loss_matches_scipy_and_decreases_with_tolerance():
    """Separate discarded probability from group approximation using a constant reward."""
    copies = 600
    counts = np.arange(copies + 1)
    errors = []
    for tolerance in (0.1, 1e-5, 1e-11):
        backend = HardBanded(
            copies // 2, corner_size=4, resolution=1.3, tail_tol=tolerance
        )
        reps = np.asarray(backend.representatives)
        q = reps / copies
        expected = binom.cdf(np.asarray(backend.begin) - 1, copies, q) + binom.sf(
            np.asarray(backend.end), copies, q
        )
        mass = drifft.Transition(backend, drifft.Neutral()).expect(
            jnp.ones(counts.size)
        )
        errors.append(expected.max())
        np.testing.assert_allclose(1 - mass[reps], expected, atol=2e-12, rtol=1e-8)
        assert errors[-1] <= tolerance
    assert errors[0] > 1e-6
    assert errors[1] < errors[0]
    assert errors[2] < errors[1]


@pytest.mark.parametrize("generations", [1, 10, 100, 1000, 5000, 10000])
def test_neutral_reduced_powers_match_fixed_representative_process(generations):
    """Check mass, positivity, endpoints, and nonrepresentative starts over long holds."""
    copies = 48
    backend = HardBanded(copies // 2, corner_size=3, resolution=1.5)
    counts = np.arange(copies + 1)
    start = np.stack(
        (counts == 1, counts == copies // 3, (counts + 1) / sum(counts + 1))
    )
    q = np.asarray(backend.representatives[backend.membership]) / copies
    represented = binom.pmf(counts[None, :], copies, q[:, None])
    reference = start @ np.linalg.matrix_power(represented, generations)
    actual = jax.vmap(
        lambda mass: (
            drifft.Sequential()
            .advance(
                backend, mass, frequency_map=drifft.Neutral(), generations=generations
            )
            .distribution
        )
    )(jnp.asarray(start))
    np.testing.assert_allclose(actual, reference, atol=1e-10, rtol=0)
    np.testing.assert_allclose(actual.sum(axis=1), 1, atol=1e-10, rtol=0)
    assert actual.min() >= 0
    if generations == 10000:
        assert actual[:, 1:-1].sum() < 1e-12


def test_larger_binomial_mixture_against_fft_and_jacobi():
    """Check rare, common, and broad inputs independently of backend compression."""
    copies = 1024
    counts = jnp.arange(copies + 1)
    starts = jnp.stack((counts == 1, counts == 356, (1 + counts) / jnp.sum(1 + counts)))
    neutral = drifft.Neutral()
    backend = HardBanded(copies // 2, corner_size=16, resolution=0.8)
    actual = jax.vmap(drifft.Transition(backend, neutral).advance)(starts)
    # The only change to the exact neutral law before tail truncation is moving
    # the parental starting mass to its group's fixed representative.
    reps = backend.representatives[backend.membership]
    represented = jax.vmap(lambda m: jnp.zeros_like(m).at[reps].add(m))(starts)
    for reference in (drifft.FFT(copies // 2), drifft.Jacobi(copies // 2)):
        expected = jax.vmap(drifft.Transition(reference, neutral).advance)(represented)
        np.testing.assert_array_less(np.abs(actual - expected).sum(axis=1), 2e-8)
