"""Finite angular-kernel actions compared with explicit CDFs and binomial derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import ndtr
from scipy.stats import binom

from drifft._backend._toeplitz import ToeplitzPlan
from drifft._backend.banded import _groups

jax.config.update("jax_enable_x64", True)


def test_first_order_action_matches_displaced_lattice_formula():
    """Check all DTE factors across skipped sites and source centers outside the core."""
    copies = 256
    cuts = np.array([65, 69, 86, 95, 110, 119, 127, 141])
    representatives = (cuts[:-1] + cuts[1:] - 1) // 2
    probabilities = np.array([0.22, 0.31, 0.36, 0.375, 0.48, 0.52, 0.59])
    plan = ToeplitzPlan(copies, cuts, representatives, 0.5, 1)
    core = plan.bind(jnp.asarray(probabilities))
    root = np.sqrt(copies)
    spacing = plan.spacing
    edge = root * np.arcsin(2 * (cuts - 0.5) / copies - 1)
    source = root * np.arcsin(2 * probabilities - 1)
    site = np.rint(edge / spacing - 0.5)
    centers = np.rint(source / spacing)[:, None]
    z = spacing * (site + 0.5 - centers)
    displacement = edge - spacing * (site + 0.5) - (source[:, None] - spacing * centers)
    cot = (1 - 2 * probabilities) / (2 * np.sqrt(probabilities * (1 - probabilities)))
    cdf = ndtr(z) + np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi) * (
        displacement + cot[:, None] * (z**2 + 2) / (6 * root)
    )
    reference = np.diff(cdf, axis=1)
    assert centers[0, 0] < site[0] and centers[-1, 0] > site[-1]
    assert np.any(np.diff(site) > 1)
    value = jnp.sin(jnp.arange(len(probabilities)))
    np.testing.assert_allclose(
        core.expect(value), reference @ value, rtol=0, atol=3e-14
    )
    np.testing.assert_allclose(
        core.advance(value), reference.T @ value, rtol=0, atol=3e-14
    )


def test_high_order_core_rows_and_selection_direction():
    """Compare shifted analytic rows and a JIT JVP against binomial cut probabilities."""
    copies, corner = 1024, 64
    group, reps = _groups(copies, corner, 0.5)
    cuts = np.r_[np.flatnonzero(np.diff(group, prepend=-1)), copies + 1][corner:-corner]
    reps = reps[corner:-corner]
    p = reps / copies
    strength = 0.05
    q = p * (1 - strength * (1 - p)) / (1 - 2 * strength * p * (1 - p))
    plan = ToeplitzPlan(copies, cuts, reps, 0.5, 12)
    value = jnp.cos(jnp.arange(len(p)) * 1.3)
    direction = 0.01 * jnp.sin(jnp.arange(len(p)) * 0.5)

    def expectation(mapping):
        return plan.bind(mapping).expect(value)

    result, tangent = jax.jit(lambda q, t: jax.jvp(expectation, (q,), (t,)))(
        jnp.asarray(q), direction
    )
    cdf = binom.cdf(cuts - 1, copies, q[:, None])
    derivative = -copies * binom.pmf(cuts - 1, copies - 1, q[:, None])
    np.testing.assert_allclose(result, np.diff(cdf) @ value, rtol=0, atol=2e-11)
    np.testing.assert_allclose(
        tangent, direction * (np.diff(derivative) @ value), rtol=0, atol=2e-10
    )


def test_low_copy_interior_rows_switch_to_binomial_at_both_ends():
    """Inside the angular core, exact rows protect small mapped allele counts."""
    from drifft import Banded, CorrectedToeplitz, Neutral, Transition

    copies = 128
    baseline = Banded(copies // 2, corner_size=4, resolution=1)
    backend = CorrectedToeplitz(copies // 2, corner_size=4, resolution=1, order=1)
    representatives = np.asarray(baseline.representatives)[4:-4]
    candidates = representatives[(representatives > 4) & (representatives < 16)]
    low = candidates[-1]
    high = copies - low
    start = jax.nn.one_hot(jnp.array([low, high]), copies + 1, dtype=jnp.float64)
    expected = jax.vmap(Transition(baseline, Neutral()).advance)(start)
    actual = jax.vmap(Transition(backend, Neutral()).advance)(start)
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)


def test_wider_displacement_envelope_includes_mutation_at_endpoints():
    """Mutation can move the binomial mean away from a zero-variance source."""
    from drifft import CorrectedToeplitz, Mutation, Transition

    copies = 128
    model = Transition(
        CorrectedToeplitz(64, corner_size=8, resolution=1, order=4, max_shift_sd=4),
        Mutation(3 / copies, 1 / copies),
    )
    expected_counts = model.expect(jnp.arange(copies + 1, dtype=jnp.float64))
    np.testing.assert_allclose(
        expected_counts[jnp.array([0, -1])], [3, copies - 1], rtol=0, atol=1e-11
    )
