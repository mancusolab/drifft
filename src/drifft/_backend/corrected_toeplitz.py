"""Lattice-corrected angular Toeplitz cores with binomial boundary blocks."""

from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ._base import AbstractTransitionBackend
from ._hybrid import Hybrid, _Core
from ._toeplitz import MIN_CORE_COPIES, ToeplitzPlan
from .banded import Banded, _expect_queries


class _ProtectedCore(eqx.Module):
    """Supply binomial core rows where the angular expansion is singular or unstable."""

    angular: _Core
    indices: jax.Array
    columns: jax.Array
    weights: jax.Array

    def expect(self, values):
        """Add exact expectations for the inactive angular rows."""
        correction = jnp.sum(self.weights * values[self.columns], axis=1)
        return self.angular.expect(values).at[self.indices].add(correction)

    def advance(self, mass):
        """Apply the transpose of the same row replacement."""
        return (
            self.angular.advance(mass)
            .at[self.columns]
            .add(self.weights * mass[self.indices, None])
        )


class _MatchedRowMass(eqx.Module):
    """Add the difference in retained binomial row mass to the core diagonal."""

    core: _Core
    diagonal: jax.Array

    def expect(self, values):
        """Apply the corrected expectation."""
        return self.core.expect(values) + self.diagonal * values

    def advance(self, mass):
        """Apply the transpose, including the same diagonal correction."""
        return self.core.advance(mass) + self.diagonal * mass


class _CountRows(eqx.Module):
    """Lift the condensed operator while retaining binomial within-group variation."""

    geometry: Banded
    rows: jax.Array
    hybrid: Hybrid
    inverse_sizes: jax.Array

    def decode(self, grouped_mass):
        """Apply binomial rows then distribute the group-total correction uniformly."""
        raw = self.geometry._decode(self.rows, grouped_mass)
        difference = self.hybrid.advance(grouped_mass) - self.geometry._encode(raw)
        corner = self.geometry.corner_size
        difference = difference.at[:corner].set(0).at[-corner:].set(0)
        return raw + (difference * self.inverse_sizes)[self.geometry.membership]

    def expect(self, values):
        """Transpose the lift, leaving the loss and fixation groups exact."""
        means = self.geometry._encode(values) * self.inverse_sizes
        corner = self.geometry.corner_size
        means = means.at[:corner].set(0).at[-corner:].set(0)
        group = self.geometry.membership
        residual = values - means[group]
        return (
            self.geometry._row_expect(self.rows, residual)
            + self.hybrid.expect(means)[group]
        )


@final
class CorrectedToeplitz(AbstractTransitionBackend):
    """Experimental fixed-group backend with a corrected Gaussian Toeplitz core.

    The interior expansion uses binomial lattice and angular rounding corrections.
    The order controls a formal asymptotic approximation. It has no uniform
    error or positivity guarantee. Check convergence for the process of interest.
    """

    pop_size: int = eqx.field(static=True)
    order: int = eqx.field(static=True)
    match_row_mass: bool = eqx.field(static=True)
    geometry: Banded
    plan: ToeplitzPlan | None
    _inverse_sizes: jax.Array
    _protected_indices: jax.Array

    def __init__(
        self,
        pop_size: int,
        *,
        corner_size: int = 128,
        resolution: float = 0.5,
        tail_tol: float = 1e-12,
        max_shift_sd: float = 2.0,
        order: int = 8,
        match_row_mass: bool = False,
    ):
        """Prepare fixed angular kernels and grouped geometry outside JIT.

        Population size counts diploids. Group resolution, corner size, binomial
        tail tolerance, and `max_shift_sd` follow Banded. Order ranges from 0
        (Gaussian kernel on rounded angular sites) to 16. All-singleton grids
        use binomial rows directly. With `match_row_mass=True`, add a diagonal
        correction to reproduce the retained binomial group row totals.
        """
        if (
            isinstance(order, bool)
            or not isinstance(order, int)
            or not 0 <= order <= 16
        ):
            raise ValueError("order must be a Python integer from 0 through 16")
        if not isinstance(match_row_mass, bool):
            raise ValueError("match_row_mass must be a Python bool")
        self.match_row_mass = match_row_mass
        self.pop_size = pop_size
        self.order = order
        geometry = Banded(
            pop_size,
            corner_size=corner_size,
            resolution=resolution,
            tail_tol=tail_tol,
            max_shift_sd=max_shift_sd,
        )
        self.geometry = geometry
        copies = 2 * pop_size
        corner = geometry.corner_size
        group_sizes = np.bincount(np.asarray(geometry.membership))
        self._inverse_sizes = jnp.asarray(1.0 / group_sizes)
        self.plan = None
        if group_sizes.size < copies + 1:
            cuts = np.r_[0, np.cumsum(group_sizes)][corner:-corner]
            reps = np.asarray(geometry.representatives)[corner:-corner]
            self.plan = ToeplitzPlan(
                copies, cuts, reps, resolution, order, tail_tol=tail_tol
            )
        lower = np.asarray(geometry._lower)[corner:-corner]
        upper = np.asarray(geometry._upper)[corner:-corner]
        possible = copies * np.minimum(lower, 1 - upper) < MIN_CORE_COPIES
        self._protected_indices = jnp.asarray(np.flatnonzero(possible), dtype=jnp.int32)

    def _bind(self, probabilities):
        """Bind coefficients to a local square map with fixed source geometry."""
        geometry = self.geometry
        assert self.plan is not None
        rows = geometry._rows(probabilities)
        corner = geometry.corner_size
        angular = self.plan.bind(
            probabilities[geometry.representatives[corner:-corner]]
        )
        core: _Core = angular
        indices = self._protected_indices
        plan = geometry.hybrid_plan
        if indices.size:
            starts = plan.starts[indices, None]
            weights = plan.aggregate(
                rows, corner + indices, corner + starts, plan.band_width
            )
            weights = jnp.where(angular.active[indices, None], 0.0, weights)
            columns = starts + jnp.arange(plan.band_width)
            core = _ProtectedCore(angular, indices, columns, weights)
        if self.match_row_mass:
            counts = geometry._counts()[corner:-corner]
            interior = (counts >= corner) & (counts <= self._gene_copies - corner)
            binomial_mass = jnp.sum(
                jnp.where(interior, rows[corner:-corner], 0), axis=1
            )
            deficit = binomial_mass - core.expect(jnp.ones_like(binomial_mass))
            core = _MatchedRowMass(core, deficit)
        return _CountRows(
            geometry, rows, plan.assemble(rows, core), self._inverse_sizes
        )

    def _local_expect(self, probabilities, values):
        if self.plan is None:
            return self.geometry._local_expect(probabilities, values)
        return self._bind(probabilities).expect(values)

    def _grouped_expect(self, probabilities, values):
        values = jnp.asarray(values, dtype=jnp.float64)
        if values.shape != self.geometry.membership.shape:
            raise ValueError(
                "CorrectedToeplitz requires 2 * pop_size + 1 destination values"
            )
        return self._local_expect(
            self.geometry._check_local(probabilities, probabilities), values
        )

    def _grouped_advance(self, probabilities, distribution):
        if self.plan is None:
            return self.geometry._grouped_advance(probabilities, distribution)
        mass = jnp.asarray(distribution, dtype=jnp.float64)
        if mass.shape != self.geometry.membership.shape:
            raise ValueError(
                "CorrectedToeplitz requires 2 * pop_size + 1 source masses"
            )
        model = self._bind(self.geometry._check_local(probabilities, probabilities))
        return model.decode(self.geometry._encode(mass))

    def expect(self, probabilities: jax.Array, values: jax.Array) -> jax.Array:
        """Evaluate local square queries with the corrected core and other queries with FFT."""
        return _expect_queries(self.geometry, self._local_expect, probabilities, values)
