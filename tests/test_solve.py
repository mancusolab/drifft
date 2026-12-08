"""Dense occupation references and solver failure diagnostics."""

# Functional Core: dense reference and solver failure contracts.
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from scipy.stats import binom

jax.config.update("jax_enable_x64", True)


# Sweep selection on one small chain; larger chains check size-dependent solves.
# test_large.py separately exercises the genuinely truncated spectral solve.
@pytest.mark.parametrize(
    "M,s", [(16, 0.0), (16, 0.001), (16, 0.5), (16, 1.0), (64, 0.001), (256, 0.5)]
)
@pytest.mark.parametrize("backend_name", ["FFT", "NUFFT"])
def test_occupation(M, s, backend_name):
    """Validate visits, total absorption time, and residuals against a dense chain."""
    import drifft as wf

    backend = getattr(wf, backend_name)(M // 2)
    x = np.arange(1, M) / M
    p = (x - s * x * (1 - x)) / (1 - 2 * s * x * (1 - x))
    Q = binom.pmf(np.arange(1, M)[None, :], M, p[:, None])
    rhs = np.eye(1, M - 1).ravel()
    exact = np.linalg.solve(np.eye(M - 1) - Q.T, rhs)
    result = wf.Transition(backend, wf.Underdominance(jnp.asarray(s))).expected_visits(
        rtol=1e-11, atol=1e-12, restart=50
    )
    assert isinstance(result, wf.ExpectedVisitsResult)
    assert bool(result.converged)
    assert result.status == wf.ExpectedVisitsStatus.successful
    assert result.solver_status == lx.RESULTS.successful
    assert float(result.residual_norm) < 2e-10
    g = np.asarray(result.visits)
    np.testing.assert_allclose(g, exact, atol=2e-9, rtol=2e-8)
    np.testing.assert_allclose(g.sum(), exact.sum(), atol=1e-8, rtol=2e-8)
    assert np.min(g) >= -2e-10
    assert np.linalg.norm(g - Q.T @ g - rhs, np.inf) < 2e-10
    u = np.random.default_rng(2).normal(size=M - 1)
    np.testing.assert_allclose(
        wf.Transition(backend, wf.Underdominance(jnp.asarray(s)))
        .as_lineax(segregating=True)
        .T.mv(jnp.asarray(u)),
        Q.T @ u,
        atol=2e-11,
    )


def test_nonconvergence_and_bicgstab():
    """Expose failed convergence and verify the alternative nonsymmetric solver."""
    import drifft as wf

    backend = wf.NUFFT(32)
    transition = wf.Transition(backend, wf.Underdominance(jnp.asarray(0.0)))
    result = transition.expected_visits(max_steps=1, restart=2, throw=False)
    assert not bool(result.converged)
    assert result.status == wf.ExpectedVisitsStatus.linear_solve_failed
    assert result.solver_status != lx.RESULTS.successful
    with pytest.raises(eqx.EquinoxRuntimeError, match="expected visits failed"):
        transition.expected_visits(max_steps=1, restart=2).visits.block_until_ready()
    result = wf.Transition(
        backend, wf.Underdominance(jnp.asarray(0.5))
    ).expected_visits(solver="bicgstab")
    assert bool(result.converged)


def test_complete_occupation_status_checks_residual_and_finiteness(monkeypatch):
    """Reject bad candidates even when the underlying solver reports success."""
    from types import SimpleNamespace

    import drifft as wf
    from drifft._solve import _solve_expected_visits

    def candidate(system, rhs, algorithm, **kwargs):
        """Report success after one action, irrespective of its true residual."""
        return SimpleNamespace(
            value=system.mv(rhs), result=lx.RESULTS.successful, stats={}
        )

    monkeypatch.setattr(lx, "linear_solve", candidate)

    def solve(scale, *, throw):
        """Control a diagonal system to exercise domain acceptance under vmap."""
        operator = lx.FunctionLinearOperator(
            lambda v: (1 - scale) * v, jax.ShapeDtypeStruct((3,), jnp.float64)
        )
        return _solve_expected_visits(operator, throw=throw)

    # The system is scale*I, and the fake candidate is scale*rhs. Only scale=1
    # is accepted in this batch; zero fails its residual, NaN/inf fail finiteness.
    result = eqx.filter_jit(jax.vmap(lambda s: solve(s, throw=False)))(
        jnp.array([1.0, 0.0, jnp.nan, jnp.inf])
    )
    np.testing.assert_array_equal(result.converged, [True, False, False, False])
    expected = (
        wf.ExpectedVisitsStatus.successful,
        wf.ExpectedVisitsStatus.unconverged,
        wf.ExpectedVisitsStatus.nonfinite,
        wf.ExpectedVisitsStatus.nonfinite,
    )
    for index, status in enumerate(expected):
        assert jax.tree.map(lambda x, i=index: x[i], result.status) == status
    assert jnp.all(result.solver_status == lx.RESULTS.successful)
    with pytest.raises(eqx.EquinoxRuntimeError, match="expected visits failed"):
        eqx.filter_jit(lambda s: solve(s, throw=True))(
            jnp.asarray(0.0)
        ).visits.block_until_ready()


def test_stationary_initializers_in_constant_history():
    """Both ancestral initializers are fixed points of their demographic update."""
    import drifft as wf

    pop_size = 8
    geometry = wf.Demography([pop_size, pop_size], [3]).prepare(backend_factory=wf.FFT)
    mutation = wf.Mutation(forward_rate=0.01, backward_rate=0.03)
    transition = wf.Transition(geometry[pop_size], mutation)
    pi = transition.equilibrium_distribution()
    assert pi.shape == (17,)
    assert jnp.min(pi) >= -1e-10
    np.testing.assert_allclose(pi.sum(), 1, atol=1e-10, rtol=0)
    np.testing.assert_allclose(pi @ (jnp.arange(17) / 16), 0.25, atol=1e-9)
    result = wf.DemographicTransition(geometry, mutation).advance(pi)
    np.testing.assert_allclose(result.distribution, pi, atol=1e-10, rtol=0)

    neutral = wf.Neutral()
    rate = 0.002
    spectrum = wf.Transition(geometry[pop_size], neutral).equilibrium_spectrum(rate)
    assert spectrum.shape == (15,)
    result = wf.DemographicTransition(geometry, neutral).advance(
        spectrum, segregating=True, singleton_mutation_rate=rate
    )
    np.testing.assert_allclose(result.distribution, spectrum, atol=1e-10, rtol=0)


@pytest.mark.parametrize(
    "sizes,durations", [([8], []), ([8, 4], [1]), ([8, 8], [1]), ([8, 4], [3])]
)
def test_demographic_initializers_match_ancestral_transition(sizes, durations):
    """Initialization depends only on the ancestral process, including with no hold."""
    import drifft as wf

    geometry = wf.Demography(sizes, durations).prepare(backend_factory=wf.Dense)
    process = wf.Mutation(forward_rate=0.03, backward_rate=0.02)
    model = wf.DemographicTransition(geometry, process)
    ancestral = wf.Transition(wf.Dense(8), process)
    pi = model.equilibrium_distribution()
    np.testing.assert_allclose(pi, ancestral.equilibrium_distribution(), atol=1e-12)
    spectrum = model.equilibrium_spectrum(0.003)
    np.testing.assert_allclose(
        spectrum, ancestral.equilibrium_spectrum(0.003), atol=1e-12
    )
    assert model.advance(pi).distribution.shape == (2 * sizes[-1] + 1,)
    assert model.advance(spectrum, segregating=True).distribution.shape == (
        2 * sizes[-1] - 1,
    )


def test_equilibrium_spectrum_rejects_overflow():
    """A finite input rate can still overflow the returned count spectrum."""
    import drifft as wf

    transition = wf.Transition(wf.Dense(4), wf.Neutral())
    with pytest.raises(eqx.EquinoxRuntimeError, match="Nonfinite equilibrium spectrum"):
        transition.equilibrium_spectrum(np.finfo(np.float64).max).block_until_ready()
