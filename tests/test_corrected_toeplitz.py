"""Public actions, epoch powers and derivatives of the corrected Toeplitz backend."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import binom

import drifft

jax.config.update("jax_enable_x64", True)


def test_grouped_rows_converge_toward_binomial_probabilities():
    """Check interior and boundary rows against independent finite binomial sums."""
    copies = 256
    banded = drifft.Banded(copies // 2, corner_size=32, resolution=0.5)
    ids = np.asarray(banded.membership)
    reps = np.asarray(banded.representatives)
    counts = np.arange(copies + 1)
    # Include the clipped first group, its neighbor, a central group, and both corners.
    indices = reps[[1, 32, 33, len(reps) // 2, -33, -2]]
    starts = jax.nn.one_hot(jnp.asarray(indices), copies + 1, dtype=jnp.float64)
    q = indices[:, None] / copies
    expected = binom.pmf(counts, copies, q)
    cuts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    errors = []
    for order in (2, 8):
        backend = drifft.CorrectedToeplitz(
            copies // 2, order=order, corner_size=32, resolution=0.5
        )
        model = drifft.Transition(backend, drifft.Neutral())
        actual = np.asarray(jax.jit(jax.vmap(model.advance))(starts))
        # Corner rows and transitions into either singleton boundary block
        # still evaluate binomial probabilities directly.
        np.testing.assert_allclose(
            actual[[0, -1]], expected[[0, -1]], atol=2e-12, rtol=0
        )
        np.testing.assert_allclose(actual[:, :32], expected[:, :32], atol=2e-12, rtol=0)
        np.testing.assert_allclose(
            actual[:, -32:], expected[:, -32:], atol=2e-12, rtol=0
        )
        delta = np.add.reduceat(actual - expected, cuts, axis=1)
        errors.append(np.max(np.sum(np.abs(delta), axis=1)))
        if order == 2:
            # Uniform lifting changes group totals, preserving expectations
            # of rewards with zero mean within every destination group.
            stops = np.r_[cuts[1:], copies + 1]
            centered = jnp.asarray(
                2 * counts - (cuts + stops - 1)[ids], dtype=jnp.float64
            )
            reference = drifft.Transition(banded, drifft.Neutral()).expect(centered)
            np.testing.assert_allclose(
                model.expect(centered), reference, rtol=0, atol=2e-13
            )
    assert errors[0] > 1e-8
    assert errors[1] < min(2e-5, errors[0] / 10)


@pytest.mark.parametrize("segregating", [False, True])
def test_reduced_powers_and_sources_match_count_operator(segregating):
    """A corrected hold acts like repeated one-step count transitions with forcing."""
    size = 32
    backend = drifft.CorrectedToeplitz(size, corner_size=8, resolution=1, order=2)
    mapping = drifft.Mutation(0.005, 0.007)
    transition = drifft.Transition(backend, mapping)
    n = 2 * size + 1 - 2 * segregating
    signed = jnp.sin(jnp.arange(n) * 0.13)
    values = jnp.cos(jnp.arange(n) * 0.47)
    # Building from expectations makes the reference independent of the forward action.
    matrix = np.asarray(
        jax.vmap(lambda row: transition.expect(row, segregating=segregating))(
            jnp.eye(n)
        )
    ).T
    np.testing.assert_allclose(
        transition.advance(signed, segregating=segregating),
        signed @ matrix,
        rtol=0,
        atol=2e-12,
    )
    np.testing.assert_allclose(
        transition.expect(values, segregating=segregating),
        matrix @ values,
        rtol=0,
        atol=2e-12,
    )
    source = jnp.zeros(n).at[0].set(0.01)
    for method, steps in (
        (drifft.Sequential(), 0),
        (drifft.Sequential(), 1),
        (drifft.Sequential(), 100),
        (drifft.PolynomialKrylov(dimension=32), 8),
    ):
        reference = np.asarray(signed)
        for _ in range(steps):
            reference = reference @ matrix + source
        result = method.advance(
            backend,
            signed,
            frequency_map=mapping,
            generations=steps,
            segregating=segregating,
            source_mass=source,
        )
        np.testing.assert_allclose(result.distribution, reference, atol=2e-10, rtol=0)


@pytest.mark.parametrize(
    "method", [drifft.Sequential(), drifft.PolynomialKrylov(dimension=12)]
)
def test_selected_hold_jvp_vjp_matches_finite_difference(method):
    """Differentiate a selected, recentered power away from integer shift switches."""
    size = 96
    backend = drifft.CorrectedToeplitz(size, corner_size=24, resolution=0.5, order=4)
    copies = 2 * size
    # At p=1/2 this additive selection strength moves the mean by more than half a bin.
    initial = jnp.zeros(copies + 1).at[copies // 2].set(1.0)
    terminal = jnp.sin(jnp.arange(copies + 1) * 0.137)

    def objective(s):
        return (
            method.advance(
                backend,
                initial,
                frequency_map=drifft.AdditiveSelection(s),
                generations=3,
            ).distribution
            @ terminal
        )

    x = jnp.asarray(0.2)
    diff = 1e-6
    reference = (objective(x + diff) - objective(x - diff)) / (2 * diff)
    tangent = jax.jit(lambda s: jax.jvp(objective, (s,), (jnp.ones_like(s),))[1])(x)
    cotangent = jax.jit(jax.grad(objective))(x)
    np.testing.assert_allclose([tangent, cotangent], reference, rtol=2e-7, atol=1e-9)


def test_rectangular_nonlocal_and_small_population():
    """Use FFT for unrelated query grids and preserve exact singleton endpoints."""
    backend = drifft.CorrectedToeplitz(4, corner_size=16, order=4)
    values = jnp.cos(jnp.arange(9))
    for q in (np.array([0.0, 0.1, 1.0]), np.linspace(1, 0, 9)):
        matrix = binom.pmf(np.arange(9), 8, q[:, None])
        direct = drifft.Transition(backend, probabilities=jnp.asarray(q))
        np.testing.assert_allclose(
            direct.expect(values), matrix @ values, rtol=0, atol=1e-11
        )
        np.testing.assert_allclose(
            direct.advance(jnp.ones(len(q))), matrix.sum(axis=0), rtol=0, atol=1e-11
        )
    model = drifft.Transition(backend, drifft.Neutral())
    np.testing.assert_allclose(
        model.expect(values)[jnp.array([0, 8])],
        values[jnp.array([0, 8])],
        atol=1e-13,
        rtol=0,
    )
    with pytest.raises((ValueError, TypeError)):
        drifft.CorrectedToeplitz(4, order=-1)
    with pytest.raises(TypeError):
        drifft.prepare_epoch(
            drifft.RationalKrylov(),
            backend,
            frequency_map=drifft.Neutral(),
            generations=3,
        )


def test_angular_recentering_switch_matches_binomial_derivative_on_each_side():
    """Probe values and one-sided derivatives at a central half-grid recentering."""
    copies = 256
    resolution = 0.5
    backend = drifft.CorrectedToeplitz(
        copies // 2, corner_size=32, resolution=resolution, order=8
    )
    reward = jnp.arange(copies + 1, dtype=jnp.float64) / copies
    midpoint = copies // 2
    # At the central representative, additive selection gives q=(2-1.5s)/(4-2s).
    # Move its angle down by half an ideal bin and solve this identity for s.
    q_switch = (1 - np.sin(resolution / (2 * np.sqrt(copies)))) / 2
    s_switch = (2 - 4 * q_switch) / (1.5 - 2 * q_switch)

    def value(s):
        mapping = drifft.AdditiveSelection(s)
        return drifft.Transition(backend, mapping).expect(reward)[midpoint]

    calculate = jax.jit(jax.vmap(jax.value_and_grad(value)))
    strengths = jnp.asarray([s_switch - 1e-7, s_switch + 1e-7])
    actual, gradients = calculate(strengths)
    # The neutral starting frequency is exactly representable, and the exact
    # count-space mean of its selected binomial row is the selected frequency.
    expected = (2 - 1.5 * strengths) / (4 - 2 * strengths)
    expected_gradient = -2 / (4 - 2 * strengths) ** 2
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-8)
    np.testing.assert_allclose(gradients, expected_gradient, rtol=0, atol=2e-6)
