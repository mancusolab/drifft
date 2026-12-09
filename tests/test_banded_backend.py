"""Count-space semantics of fixed-group Wright–Fisher transitions and powers."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import binom

import drifft
from drifft._backend._hard_banded import HardBanded

jax.config.update("jax_enable_x64", True)


def _represented(backend, frequency_map):
    """Expand the representative rows independently using SciPy's binomial law."""
    copies = 2 * backend.pop_size
    reps = np.asarray(backend.representatives)
    q = np.asarray(frequency_map.apply(jnp.arange(copies + 1) / copies))
    counts = np.arange(copies + 1)
    rows = binom.pmf(counts, copies, q[reps, None])
    plan = backend.hybrid_plan
    rows *= (counts >= np.asarray(plan.begin)[:, None]) & (
        counts <= np.asarray(plan.end)[:, None]
    )
    return rows[np.asarray(backend.membership)]


@pytest.mark.parametrize("segregating", [True, False])
def test_reduced_epoch_and_affine_sources(segregating):
    """Match iterated population-space dynamics, including killed endpoint paths."""
    backend = HardBanded(16, corner_size=2, resolution=1.8)
    mapping = drifft.Mutation(0.015, 0.01)
    matrix = _represented(backend, mapping)
    transition = drifft.Transition(backend, mapping)
    if segregating:
        matrix = matrix[1:-1, 1:-1]
    n = len(matrix)
    mass = jnp.linspace(-0.1, 0.2, n)
    values = jnp.cos(jnp.arange(n))
    source = jnp.zeros(n).at[0].set(0.01)
    np.testing.assert_allclose(
        transition.expect(values, segregating=segregating),
        matrix @ values,
        atol=2e-13,
        rtol=0,
    )
    np.testing.assert_allclose(
        transition.advance(mass, segregating=segregating),
        mass @ matrix,
        atol=2e-13,
        rtol=0,
    )
    assert backend.representatives.size < 33
    for steps in (0, 1, 8):
        expected = np.asarray(mass)
        for _ in range(steps):
            expected = expected @ matrix + source
        for method in (drifft.Sequential(), drifft.PolynomialKrylov(dimension=24)):
            actual = method.advance(
                backend,
                mass,
                frequency_map=mapping,
                generations=steps,
                segregating=segregating,
                source_mass=source,
            )
            np.testing.assert_allclose(
                actual.distribution, expected, atol=5e-12, rtol=0
            )


@pytest.mark.parametrize(
    "method", [drifft.Sequential(), drifft.PolynomialKrylov(dimension=16)]
)
def test_epoch_derivative_against_differentiated_representative_rows(method):
    """Differentiate selected and mutated powers against an independent dense model."""
    backend = HardBanded(9, corner_size=2, resolution=2)
    n = 18
    grid = jnp.arange(n + 1) / n
    mass = jnp.linspace(0.1, 0.6, n + 1)
    values = jnp.cos(grid * 4)
    counts = jnp.arange(n + 1)

    coefficients = jnp.array([math.comb(n, k) for k in range(n + 1)])
    plan = backend.hybrid_plan
    retained = (counts >= plan.begin[:, None]) & (counts <= plan.end[:, None])

    def objective(theta, reference):
        mapping = drifft.Composition(
            drifft.AdditiveSelection(theta[0]), drifft.Mutation(theta[1], 0.01)
        )
        if reference:
            q = mapping.apply(grid)[backend.representatives, None]
            rows = retained * coefficients * q**counts * (1 - q) ** (n - counts)
            return mass @ jnp.linalg.matrix_power(rows[backend.membership], 5) @ values
        return (
            method.advance(
                backend, mass, frequency_map=mapping, generations=5
            ).distribution
            @ values
        )

    params = jnp.array([[0.025, 0.012], [0.030, 0.016]])

    def gradients(reference):
        return jax.jit(jax.vmap(jax.grad(lambda t: objective(t, reference))))(params)

    np.testing.assert_allclose(gradients(False), gradients(True), atol=1e-9, rtol=1e-9)


def test_history_boundary_and_source_duality():
    """Check chronological size changes and both orientations of an affine history."""
    geometry = drifft.Demography([8, 5], [4]).prepare(
        backend_factory=lambda size: HardBanded(size, corner_size=2, resolution=2)
    )
    mapping = drifft.Mutation(0.02, 0.01)
    model = drifft.DemographicTransition(geometry, mapping)
    mass = jnp.linspace(0.1, 0.2, 15)
    values = jnp.sin(jnp.arange(9))
    final = model.advance(
        mass, segregating=True, singleton_mutation_rate=0.002
    ).distribution
    target = np.array(mass)
    hold = _represented(geometry[8], mapping)[1:-1, 1:-1]
    for _ in range(3):
        target = target @ hold
        target[0] += 16 * 0.002
    q = np.asarray(mapping.apply(jnp.arange(17) / 16))[1:-1]
    target = target @ binom.pmf(np.arange(1, 10), 10, q[:, None])
    target[0] += 10 * 0.002
    backward = model.expect(values, segregating=True, singleton_mutation_rate=0.002)
    np.testing.assert_allclose(final, target, atol=2e-10, rtol=0)
    np.testing.assert_allclose(
        final @ values, mass @ backward.values + backward.offset, atol=2e-10, rtol=0
    )


def test_nonlocal_probabilities_and_unsupported_holds():
    """Use full-grid FFT for arbitrary queries and reject nonlocal grouped models."""
    backend = HardBanded(12, corner_size=2, resolution=2)
    transition = drifft.Transition(backend, drifft.Neutral())
    values = jnp.sin(jnp.arange(25))
    # Local explicit rows have the same representation as a bound map.
    local = drifft.Transition(backend, probabilities=transition.probabilities)
    np.testing.assert_allclose(
        local.expect(values), transition.expect(values), atol=2e-13, rtol=0
    )
    # Change only a nonrepresentative entry, preserving every sampled row.
    i = int(np.setdiff1d(np.arange(25), np.asarray(backend.representatives))[0])
    q = transition.probabilities.at[i].set(1.0)
    matrix = binom.pmf(np.arange(25), 24, np.asarray(q)[:, None])
    explicit = drifft.Transition(backend, probabilities=q)
    np.testing.assert_allclose(
        explicit.expect(values), matrix @ values, atol=2e-10, rtol=0
    )
    np.testing.assert_allclose(
        explicit.advance(values), matrix.T @ values, atol=2e-10, rtol=0
    )
    mapping = drifft.FrequencyMap(lambda _: q)
    with pytest.raises(eqx.EquinoxRuntimeError):
        drifft.Transition(backend, mapping).advance(values).block_until_ready()
    with pytest.raises(eqx.EquinoxRuntimeError):
        drifft.Sequential().advance(
            backend, values, frequency_map=mapping, generations=0
        ).distribution.block_until_ready()
    with pytest.raises(TypeError, match="shifted solves"):
        drifft.prepare_epoch(
            drifft.RationalKrylov(),
            backend,
            frequency_map=drifft.Neutral(),
            generations=3,
        )


def test_prepared_problem_reuse_across_jit_boundary():
    """Reuse traced preparation for different inputs outside the assembling transform."""
    backend = HardBanded(8, corner_size=2)
    method = drifft.Sequential()
    prepare = eqx.filter_jit(
        lambda mutation: drifft.prepare_epoch(
            method,
            backend,
            frequency_map=drifft.Mutation(mutation, 0.01),
            generations=4,
        )
    )
    problem = prepare(jnp.array(0.02))
    matrix = _represented(backend, drifft.Mutation(0.02, 0.01))
    for index in (1, 8):
        seed = jnp.eye(17)[index]
        result = problem.result(method.solve(problem, problem.encode(seed)))
        np.testing.assert_allclose(
            result.distribution,
            np.linalg.matrix_power(matrix, 4)[index],
            atol=1e-12,
            rtol=0,
        )


@pytest.mark.parametrize(
    "options",
    [
        {"pop_size": 0},
        {"corner_size": 0},
        {"resolution": float("inf")},
        {"resolution": 0},
        {"tail_tol": 0},
        {"tail_tol": 1},
    ],
)
def test_invalid_geometry(options):
    """Reject unsupported static configurations before allocating sampling windows."""
    with pytest.raises(ValueError):
        HardBanded(**({"pop_size": 1} | options))


def test_overlapping_corners_and_endpoint_derivatives():
    """A two-copy population remains exact at both endpoints under directional mutation."""
    backend = HardBanded(1, corner_size=128)
    np.testing.assert_array_equal(backend.representatives, [0, 1, 2])
    values = jnp.array([0.2, -0.7, 0.4])

    def expectation(rate):
        return drifft.Transition(backend, drifft.Mutation(rate, rate)).expect(values)

    derivative = jax.jit(jax.jacfwd(expectation))(0.0)
    np.testing.assert_allclose(
        derivative,
        [2 * (values[1] - values[0]), 0, 2 * (values[1] - values[2])],
        atol=1e-13,
        rtol=0,
    )


def test_history_selection_and_mutation_derivatives_across_size_change():
    """Differentiate an affine grouped hold followed by rectangular FFT sampling."""
    geometry = drifft.Demography([7, 5], [4]).prepare(
        backend_factory=lambda n: HardBanded(n, resolution=1.5, corner_size=2)
    )
    backend = geometry[7]
    assert isinstance(backend, HardBanded)
    terminal = jnp.cos(jnp.arange(9))
    initial = jnp.arange(13) / 13

    def objectives(parameters, direction):
        selection, mutation = parameters
        mapping = drifft.Composition(
            drifft.AdditiveSelection(selection), drifft.Mutation(mutation, 0.01)
        )
        model = drifft.DemographicTransition(geometry, mapping)
        if direction == "backward":
            result = model.expect(
                terminal, segregating=True, singleton_mutation_rate=0.003
            )
            return initial @ result.values + result.offset
        if direction == "forward":
            return (
                model.advance(
                    initial, segregating=True, singleton_mutation_rate=0.003
                ).distribution
                @ terminal
            )
        q = mapping.apply(jnp.arange(15) / 14)

        def interior(copies, probabilities):
            k = jnp.arange(1, copies)
            coeff = jnp.asarray([math.comb(copies, i) for i in range(1, copies)])
            p = probabilities[:, None]
            return coeff * p**k * (1 - p) ** (copies - k)

        hold = interior(14, q[backend.representatives])[backend.membership[1:-1]]
        mass = initial
        for _ in range(3):
            mass = (mass @ hold).at[0].add(14 * 0.003)
        return (mass @ interior(10, q[1:-1])).at[0].add(10 * 0.003) @ terminal

    theta = jnp.array([0.025, 0.01])
    expected = jax.grad(objectives)(theta, "reference")
    gradient = jax.jit(jax.grad(objectives), static_argnums=1)
    for direction in ("forward", "backward"):
        actual = gradient(theta, direction)
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)


def test_rectangular_queries_reuse_fft_geometry(monkeypatch):
    """Repeated direct calls reuse the FFT plan and keep query probabilities dynamic."""
    from drifft._backend import _count_windows as banded

    backend = HardBanded(11)
    constructor = drifft.FFT
    plans = []

    def record_plan(pop_size):
        plans.append(pop_size)
        return constructor(pop_size)

    monkeypatch.setattr(banded, "FFT", record_plan)
    values = jnp.arange(23, dtype=jnp.float64)
    for probabilities in ([0.25, 0.5, 0.75], [0.1, 0.3, 0.6]):
        output = backend.expect(probabilities, values)
        np.testing.assert_allclose(
            output, 22 * np.asarray(probabilities), rtol=0, atol=1e-12
        )
    assert len(plans) <= 1
