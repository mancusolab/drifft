"""Independent group aggregation and transpose checks for compact hybrid storage."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from drifft._backend._hybrid import plan_hybrid

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize(
    ("lengths", "corner", "windows"),
    [
        # Local, overlapping support with condensed count groups and all interfaces.
        (
            [1, 1, 2, 3, 2, 1, 1],
            2,
            [(0, 4), (0, 5), (0, 6), (1, 9), (2, 10), (5, 10), (6, 10)],
        ),
        # Opposite-corner links; invalid lanes of padded PMF rows carry large values.
        ([1, 1, 1], 1, [(1, 2), (0, 2), (0, 0)]),
        # Empty interior.
        ([1, 1, 1, 1], 2, [(0, 3), (1, 1), (0, 0), (0, 3)]),
        # Nonlocal incoming support requiring a scatter for the transpose.
        ([1] * 9, 1, [(0, 0)] + [(4, 4)] * 7 + [(8, 8)]),
        # No corner blocks; uncovered columns between disjoint row windows.
        ([2, 1, 3, 1], 0, [(0, 1), (0, 1), (6, 6), (6, 6)]),
    ],
)
def test_hybrid_matches_independent_aggregation(lengths, corner, windows):
    """Preserve the original coefficients for both orientations and their gradients."""
    membership = np.repeat(np.arange(len(lengths)), lengths)
    begin, end = np.array(windows).T
    plan = plan_hybrid(membership, begin, end, corner)
    rng = np.random.default_rng(240)
    weights = rng.normal(size=(len(lengths), max(end - begin) + 1))
    dense = np.zeros((len(lengths), len(lengths)))
    for row, (first, last) in enumerate(windows):
        for count in range(first, last + 1):
            dense[row, membership[count]] += weights[row, count - first]
        weights[row, last - first + 1 :] = 1e10
    vector = jnp.asarray(rng.normal(size=len(lengths)))
    batch = jnp.stack((vector, -vector))
    model = eqx.filter_jit(plan.assemble)(jnp.asarray(weights))
    np.testing.assert_allclose(
        jax.vmap(model.expect)(batch), batch @ dense.T, atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(
        jax.vmap(model.advance)(batch), batch @ dense, atol=1e-13, rtol=0
    )
    derivative = jax.grad(lambda w: jnp.sum(plan.assemble(w).advance(vector)))(weights)
    mask = np.arange(weights.shape[1]) <= (end - begin)[:, None]
    np.testing.assert_array_equal(derivative, np.asarray(vector)[:, None] * mask)
