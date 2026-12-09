"""Check the optional diagonal row-mass correction in condensed coordinates."""

import jax
import jax.numpy as jnp
import numpy as np

import drifft

jax.config.update("jax_enable_x64", True)


def test_row_mass_correction_is_the_represented_binomial_deficit():
    """Match the actual retained binomial mass, adding only a diagonal term."""
    size = 48
    grouped = drifft.Banded(size, corner_size=6, resolution=1, tail_tol=1e-5)
    ids = np.asarray(grouped.membership)
    reps = np.asarray(grouped.representatives)
    indicators = jnp.eye(len(reps))[:, ids]
    mapping = drifft.AdditiveSelection(0.02)

    def matrix(backend):
        model = drifft.Transition(backend, mapping)
        return np.asarray(jax.vmap(model.expect)(indicators))[:, reps].T

    def corrected(match):
        return drifft.CorrectedToeplitz(
            size,
            corner_size=6,
            resolution=1,
            tail_tol=1e-5,
            order=1,
            match_row_mass=match,
        )

    raw = matrix(corrected(False))
    matched = matrix(corrected(True))
    reference = matrix(grouped)
    deficit = (reference - raw).sum(axis=1)
    assert np.max(np.abs(deficit)) > 1e-6
    np.testing.assert_allclose(matched - raw, np.diag(deficit), atol=2e-14, rtol=0)
    mass = jnp.linspace(-0.1, 0.2, len(reps))
    start = jnp.zeros(2 * size + 1).at[reps].set(mass)
    result = drifft.Transition(corrected(True), mapping).advance(start)
    np.testing.assert_allclose(
        grouped._encode(result), mass @ matched, atol=2e-14, rtol=0
    )
