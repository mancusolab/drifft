"""Independent count-window and transpose checks for compact hybrid storage."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from drifft._backend._hybrid import plan_windows

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize(
    ("corner", "windows"),
    [
        # Overlapping count windows crossing both corner interfaces.
        (
            2,
            [(0, 3), (0, 4), (0, 5), (1, 5), (2, 6), (3, 6), (4, 6)],
        ),
        # Opposite-corner links; invalid lanes of padded PMF rows carry large values.
        (1, [(1, 2), (0, 2), (0, 0)]),
        # Empty interior.
        (2, [(0, 3), (1, 1), (0, 0), (0, 3)]),
        # Nonlocal incoming support requiring a scatter for the transpose.
        (1, [(0, 0)] + [(4, 4)] * 7 + [(8, 8)]),
        # No corner blocks; uncovered columns between disjoint row windows.
        (0, [(0, 0), (0, 0), (3, 3), (3, 3)]),
    ],
)
def test_hybrid_matches_count_rows(corner, windows):
    """Preserve the original coefficients for both orientations and their gradients."""
    size = len(windows)
    begin, end = np.array(windows).T
    plan = plan_windows(begin, end, corner, begin, end)
    rng = np.random.default_rng(240)
    weights = rng.normal(size=(size, max(end - begin) + 1))
    dense = np.zeros((size, size))
    for row, (first, last) in enumerate(windows):
        for count in range(first, last + 1):
            dense[row, count] = weights[row, count - first]
        weights[row, last - first + 1 :] = 1e10
    vector = jnp.asarray(rng.normal(size=size))
    batch = jnp.stack((vector, -vector))
    model = eqx.filter_jit(plan.assemble_count_rows)(jnp.asarray(weights))
    # Forward slot k in row i represents dense.T[i, i + k - lower].
    forward = np.zeros((size, plan.upper_bandwidth + plan.lower_bandwidth + 1))
    i, j = np.nonzero(dense.T)
    forward[i, plan.upper_bandwidth + j - i] = dense.T[i, j]
    np.testing.assert_array_equal(model.forward_band(), forward)
    np.testing.assert_allclose(
        jax.vmap(model.expect)(batch), batch @ dense.T, atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(
        jax.vmap(model.advance)(batch), batch @ dense, atol=1e-13, rtol=0
    )
    derivative = jax.grad(
        lambda w: jnp.sum(plan.assemble_count_rows(w).advance(vector))
    )(weights)
    mask = np.arange(weights.shape[1]) <= (end - begin)[:, None]
    np.testing.assert_array_equal(derivative, np.asarray(vector)[:, None] * mask)
