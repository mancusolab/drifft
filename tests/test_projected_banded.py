"""Full-count, compact algebra and derivative checks for projected Banded."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import binom

import drifft

jax.config.update("jax_enable_x64", True)


def test_compact_projection_against_independent_cardinal_polynomials():
    """Every compact coefficient and both directions agree with explicit R E."""
    m = 128
    backend = drifft.Banded(m // 2, corner_size=4, resolution=5, nodes_per_element=5)
    b, r = backend.corner_size, backend.nodes_per_element
    p = np.arange(m + 1) / m
    # Nonmonotone within the envelope, stressing assumptions in compact support.
    q = p + 0.007 * np.sin(np.arange(m + 1) * 0.8) * p * (1 - p)
    weights, rows = backend._bind(jnp.asarray(q))
    nodes = np.asarray(backend.nodes).copy()
    nodes[:b], nodes[-b:] = q[:b], q[-b:]
    R = binom.pmf(np.arange(m + 1), m, nodes[:, None])
    R *= (np.arange(m + 1) >= np.asarray(backend.plan.begin)[:, None]) & (
        np.arange(m + 1) <= np.asarray(backend.plan.end)[:, None]
    )
    E = np.zeros((m + 1, len(nodes)))
    E[:b, :b] = E[-b:, -b:] = np.eye(b)
    for i in range(b, m + 1 - b):
        g = np.searchsorted(backend.edges, q[i], side="right") - 1
        idx = b + g * r + np.arange(r)
        for a in idx:
            others = nodes[idx[idx != a]]
            E[i, a] = np.prod((q[i] - others) / (nodes[a] - others))
    eye = jnp.eye(nodes.size)
    C = backend._assemble(weights, rows)
    lower, upper = backend.plan.upper_bandwidth, backend.plan.lower_bandwidth
    packed = C.forward_band()
    i = np.arange(nodes.size)[:, None]
    j = i + np.arange(lower + upper + 1) - lower
    expected = np.where(
        (j >= 0) & (j < nodes.size), (R @ E).T[i, j.clip(0, nodes.size - 1)], 0
    )
    np.testing.assert_allclose(packed, expected, atol=1e-13)
    np.testing.assert_allclose(jax.vmap(C.advance)(eye), R @ E, atol=1e-13)
    np.testing.assert_allclose(jax.vmap(C.expect)(eye), (R @ E).T, atol=1e-13)
    np.testing.assert_allclose(
        jax.vmap(lambda x: backend._encode(weights, x))(jnp.eye(m + 1)), E, atol=1e-13
    )
    exact = binom.pmf(np.arange(m + 1), m, q[:, None])
    errors = np.abs(E @ R - exact).sum(axis=1)
    assert np.isfinite(errors).all()
    # The interpolation bound is finite only for elements strictly inside (0,1).
    assert errors.max() <= np.exp(backend.log_projection_bound) + 1e-13
    np.testing.assert_allclose(E.sum(axis=1), 1, atol=1e-13)
    assert np.sum(abs(E), axis=1).max() < 3
    for t in (0, 1, 2, 10):
        actual = (
            drifft.Sequential()
            .advance(
                backend,
                jnp.eye(m + 1)[31],
                frequency_map=drifft.FrequencyMap(lambda _: jnp.asarray(q)),
                generations=t,
            )
            .distribution
        )
        np.testing.assert_allclose(
            actual, np.linalg.matrix_power(E @ R, t)[31], atol=4e-13
        )


@pytest.mark.parametrize(
    "method",
    [
        drifft.Sequential(),
        drifft.PolynomialKrylov(dimension=16),
        drifft.RationalKrylov(dimension=32),
    ],
)
def test_projected_epoch_derivatives_with_absorption_and_source(method):
    """Selected/mutated projected powers agree with full-count derivatives."""
    m = 384
    geom = drifft.Banded(m // 2, corner_size=24, resolution=3, nodes_per_element=16)
    assert geom.edges.size
    mass = jnp.ones(m - 1) / (m - 1)
    source = jnp.zeros_like(mass).at[0].set(0.01)
    reward = jnp.cos(jnp.arange(m - 1) * 0.03)

    def objective(theta, backend, solver):
        mapping = drifft.Composition(
            drifft.Underdominance(theta[0]), drifft.Mutation(theta[1], 0.003)
        )
        return (
            solver.advance(
                backend,
                mass,
                frequency_map=mapping,
                generations=4,
                segregating=True,
                source_mass=source,
            ).distribution
            @ reward
        )

    def values(backend, solver):
        return jax.jit(
            jax.vmap(jax.value_and_grad(lambda x: objective(x, backend, solver)))
        )(jnp.array([[0.01, 0.002], [0.03, 0.001]]))

    expected = values(drifft.Dense(m // 2), drifft.Sequential())
    actual = values(geom, method)
    for a, e in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, e, atol=3e-10, rtol=1e-9)
    if isinstance(method, drifft.RationalKrylov):
        theta = jnp.array([0.01, 0.002])
        direction = jnp.array([0.2, -0.5])
        _, tangent = jax.jit(
            lambda x, dx: jax.jvp(lambda t: objective(t, geom, method), (x,), (dx,))
        )(theta, direction)
        np.testing.assert_allclose(tangent, expected[1][0] @ direction, atol=3e-10)


def test_element_and_root_crossings():
    """The chosen interval and removable-pole formula preserve linear derivatives."""
    m = 256
    geom = drifft.Banded(m // 2, corner_size=12, resolution=4, nodes_per_element=8)
    grid = jnp.arange(m + 1) / m
    node = float(geom.nodes[geom.nodes.size // 2])
    source = round(node * m)
    weights, _ = geom._bind(grid.at[source].set(node))
    assert np.count_nonzero(weights[1][source - geom.corner_size]) == 1
    for point in (
        node,
        float(geom.edges[geom.edges.size // 2]),
    ):
        i = round(point * m)

        def f(q, i=i):
            return geom._grouped_expect(grid.at[i].set(q), grid)[i]

        offsets = point + jnp.array([-1e-10, 0, 1e-10])
        value, slope = jax.jit(jax.vmap(jax.value_and_grad(f)))(offsets)
        np.testing.assert_allclose(value, offsets, atol=1e-13)
        np.testing.assert_allclose(slope, 1, atol=1e-11)


def test_projected_small_exact_and_rectangular():
    """Overlapping corners and size-changing queries preserve direct binomial laws."""
    backend = drifft.Banded(7)
    assert not backend.edges.size
    value = jnp.sin(jnp.arange(15))
    for q in (jnp.arange(15) / 14, jnp.array([0.0, 0.13, 0.4, 0.9, 1.0])):
        expected = binom.pmf(np.arange(15), 14, np.asarray(q)[:, None]) @ value
        np.testing.assert_allclose(backend.expect(q, value), expected, atol=2e-11)


def test_projected_demography_changes_size():
    """Projected holds with immigration compose with rectangular sampling."""
    model = drifft.Composition(
        drifft.Underdominance(0.03), drifft.Mutation(0.001, 0.002)
    )
    history = drifft.Demography([140, 100], [5])

    def evolve(factory):
        transition = drifft.DemographicTransition(
            history.prepare(backend_factory=factory), model
        )
        seed = jnp.zeros(279).at[80].set(1)
        observable = jnp.sin(jnp.arange(199) * 0.05)
        mass = transition.advance(
            seed, segregating=True, singleton_mutation_rate=1e-5
        ).distribution
        backward = transition.expect(
            observable, segregating=True, singleton_mutation_rate=1e-5
        )
        np.testing.assert_allclose(
            mass @ observable, seed @ backward.values + backward.offset, atol=3e-11
        )
        return mass

    reference = evolve(drifft.Dense)
    actual = evolve(
        lambda n: drifft.Banded(n, corner_size=24, resolution=3, nodes_per_element=12)
    )
    np.testing.assert_allclose(actual, reference, atol=3e-10)


def test_mixed_domain_vmap_and_invalid_hold():
    """Choose FFT per explicit query and enforce the domain of a prepared hold."""
    import equinox as eqx

    m = 96
    backend = drifft.Banded(m // 2, corner_size=4, nodes_per_element=6, resolution=4)
    grid = jnp.arange(m + 1) / m
    q = jnp.stack((grid, grid[::-1]))
    reward = grid**2
    result = jax.jit(jax.vmap(backend.expect, in_axes=(0, None)))(q, reward)
    np.testing.assert_allclose(result, q * q + q * (1 - q) / m, atol=3e-10)
    with pytest.raises(eqx.EquinoxRuntimeError):
        drifft.Sequential().advance(
            backend,
            reward,
            frequency_map=drifft.FrequencyMap(lambda _: q[1]),
            generations=2,
        ).distribution.block_until_ready()


def test_projection_bound_and_tail_for_interior_elements():
    """The analytic interpolation plus tail estimate bounds every measured row."""
    m = 160
    backend = drifft.Banded(
        m // 2,
        corner_size=16,
        resolution=3,
        nodes_per_element=6,
        max_shift_sd=0.5,
        tail_tol=1e-10,
    )
    q = jnp.arange(m + 1) / m
    weights, rows = backend._bind(q)
    encoded = jax.vmap(lambda x: backend._encode(weights, x))(jnp.eye(m + 1))
    projected = jax.vmap(lambda x: backend._decode(rows, x))(encoded)
    exact = binom.pmf(np.arange(m + 1), m, np.asarray(q)[:, None])
    remainder = np.exp(backend.log_projection_bound)
    assert 0 < remainder < 1
    omitted = np.sum(abs(encoded), axis=1).max() * backend.tail_tol
    assert np.max(np.abs(projected - exact).sum(axis=1)) <= remainder + omitted + 2e-13


def test_neutral_grid_with_zero_displacement_budget():
    """Host and compiled float64 evaluations of i/M can differ by an ulp."""
    backend = drifft.Banded(300, max_shift_sd=0)
    transition = drifft.Transition(backend, drifft.Neutral())
    reward = jnp.arange(601) / 600
    np.testing.assert_allclose(transition.expect(reward), reward, atol=1e-12)


def test_tiny_resolution_uses_exact_count_grid():
    """Fine meshes fall back before the requested element count can overflow."""
    backend = drifft.Banded(32, corner_size=4, resolution=1e-320)
    np.testing.assert_array_equal(backend.nodes, np.arange(65) / 64)
    assert backend.edges.size == 0


def test_prepared_banded_epoch_is_reusable_across_methods():
    """All methods consume the compact epoch, including its affine source."""
    from unittest.mock import patch

    from drifft._evolution import band_lu
    from drifft._evolution.operators import _rational_operator

    backend = drifft.Banded(96, corner_size=8, resolution=6, nodes_per_element=8)
    mapping = drifft.Mutation(0.001, 0.002)

    def prepare(method):
        return drifft.prepare_epoch(
            method,
            backend,
            frequency_map=mapping,
            generations=17,
            segregating=True,
            source_mass=jnp.full(191, 0.0001),
        )

    methods = (drifft.Sequential(), drifft.PolynomialKrylov(), drifft.RationalKrylov())
    problem = prepare(methods[0])
    for method in methods[1:]:
        assert isinstance(prepare(method).operator, band_lu.CompactBandedOperator)
    compact = problem.operator
    assert isinstance(compact, band_lu.CompactBandedOperator)
    packed = _rational_operator(compact)
    assert packed.band.shape == (
        backend.nodes.size,
        backend.plan.lower_bandwidth + backend.plan.upper_bandwidth + 1,
    )
    expected = jax.vmap(compact.mv)(jnp.eye(backend.nodes.size + 1)).T
    np.testing.assert_allclose(packed.as_matrix(), expected, rtol=0, atol=1e-14)

    rhs = jnp.linspace(-1.0, 2.0, expected.shape[0])
    reference = np.linalg.matrix_power(np.asarray(expected), problem.steps) @ rhs
    for method in methods:
        with patch.object(band_lu, "factor_band", wraps=band_lu.factor_band) as factor:
            result = method.solve(problem, rhs)
        assert factor.call_count == int(isinstance(method, drifft.RationalKrylov))
        assert bool(result.solve_success)
        np.testing.assert_allclose(result.state, reference, atol=1e-8)
    np.testing.assert_allclose(compact.T.mv(rhs), expected.T @ rhs, atol=1e-13)
    shift = 11.5
    for operator, matrix in (
        (packed, expected),
        (packed.T, expected.T),
    ):
        x, success = operator.shifted_solve(shift)(rhs)
        assert bool(success)
        np.testing.assert_allclose(
            (1 + shift) * x - shift * (matrix @ x), rhs, atol=2e-13
        )


@pytest.mark.parametrize("lower,upper", [(2, 1), (1, 3), (0, 2), (2, 0), (0, 0)])
def test_banded_factor_solve_and_transpose(lower, upper):
    """Partial pivots, fill-in and both substitutions reproduce the dense solves."""
    from drifft._evolution.band_lu import factor_band

    n = 9
    rng = np.random.default_rng(91)
    rows = np.arange(n)[:, None]
    cols = rows + np.arange(lower + upper + 1) - lower
    packed = np.where((cols >= 0) & (cols < n), rng.normal(size=cols.shape), 0)
    if lower and upper:
        packed[0, lower] = 0
    dense = np.zeros((n, n))
    np.add.at(dense, (rows, cols.clip(0, n - 1)), packed)
    factor = factor_band(jnp.asarray(packed), lower)
    assert bool(factor.valid)
    if lower and upper:
        assert int(factor.pivots[0]) > 0
    rhs = rng.normal(size=n)
    for transpose in (False, True):
        matrix = dense.T if transpose else dense
        x = factor.solve(jnp.asarray(rhs), transpose=transpose)
        np.testing.assert_allclose(matrix @ x, rhs, rtol=2e-12, atol=2e-12)
    assert not bool(factor_band(jnp.zeros_like(packed), lower).valid)


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize(
    "has_source,band_active,source_active",
    [
        (False, True, False),
        (True, True, True),
        (True, False, True),
        (True, True, False),
        (True, False, False),
    ],
)
def test_packed_band_pullback_matches_action_vjp(
    transposed, has_source, band_active, source_active
):
    """Check every packed slot and inactive leaf against ordinary AD of mv."""
    import equinox as eqx

    from drifft._evolution.band_lu import PackedBandedOperator
    from drifft._evolution.operators import _contract_operator_factors

    rng = np.random.default_rng(51)
    n, width, rank = 9, 6, 4
    band = jnp.asarray(rng.normal(size=(n, width)))
    columns = np.arange(n)[:, None] + np.arange(width) - 1
    band = jnp.where((columns >= 0) & (columns < n), band, 0.0)
    source = jnp.asarray(rng.normal(size=n)) if has_source else None
    operator = PackedBandedOperator(band, 1, source=source, transposed=transposed)
    template = operator
    if not band_active:
        template = eqx.tree_at(lambda op: op.band, template, None)
    if has_source and not source_active:
        template = eqx.tree_at(lambda op: op.source, template, None)
    left, right = jnp.asarray(rng.normal(size=(2, n + int(has_source), rank)))
    _, pullback = eqx.filter_vjp(lambda op: jax.vmap(op.mv)(right.T), operator)
    expected = pullback(left.T)[0]
    actual = eqx.filter_jit(_contract_operator_factors)(operator, template, left, right)
    assert jax.tree.structure(actual) == jax.tree.structure(template)
    for value, reference, active in (
        (actual.band, expected.band, band_active),
        (actual.source, expected.source, source_active),
    ):
        if active:
            np.testing.assert_allclose(value, reference, rtol=1e-12, atol=1e-12)
