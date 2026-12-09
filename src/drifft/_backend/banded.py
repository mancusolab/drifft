"""Local Chebyshev projection of binomial transition rows in offspring probability."""

import math
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln
from scipy.stats import binom

from ._base import AbstractTransitionBackend
from ._binomial import _binomial_weights
from ._count_windows import (
    _expect_queries,
    _log_binomial_coefficients,
    _probability_bounds,
    _windows,
)
from ._hybrid import HybridPlan, plan_windows


def _interpolation_grid(lower, upper, copies, corner, resolution, order):
    """Choose exact count nodes or an angular mesh of local Chebyshev roots."""
    first, last = lower[corner], upper[copies - corner]
    angles = 2 * np.arcsin(np.sqrt([first, last]))
    span = (angles[1] - angles[0]) * math.sqrt(copies)
    # Check the dimension before division: tiny resolutions can overflow even
    # though the exact-count fallback needs only copies + 1 entries.
    max_groups = (copies - 2 * corner) // order
    if max_groups == 0 or resolution < span / max_groups:
        return np.empty(0), np.arange(corner, copies + 1 - corner) / copies, np.empty(0)

    groups = max(1, math.ceil(span / resolution))
    edges = np.sin(np.linspace(*angles, groups + 1) / 2) ** 2
    edges[0], edges[-1] = first, last
    indices = np.arange(order)
    gamma = (indices + 0.5) * np.pi / order
    nodes = edges[:-1, None] + 0.5 * np.diff(edges)[:, None] * (1 - np.cos(gamma))
    return edges, nodes.ravel(), (-1.0) ** indices * np.sin(gamma)


def _sample_core_rows(copies, nodes, begin, end, width):
    """Cache the fixed binomial windows with at most 128 temporary rows."""
    rows = np.empty((nodes.size, width))
    offsets = np.arange(width)
    for start in range(0, nodes.size, 128):
        batch = slice(start, start + 128)
        counts = begin[batch, None] + offsets
        rows[batch] = np.where(
            counts <= end[batch, None], binom.pmf(counts, copies, nodes[batch, None]), 0
        )
    return rows


@final
class Banded(AbstractTransitionBackend):
    """Experimental piecewise Chebyshev projection with a compact reduced band.

    Geometry is prepared outside JIT. Each interior source probability selects
    one interval on a fixed angular mesh and interpolates in probability. The
    exact corner rows and interpolation weights depend on the frequency map.
    """

    pop_size: int = eqx.field(static=True)
    corner_size: int = eqx.field(static=True)
    resolution: float = eqx.field(static=True)
    nodes_per_element: int = eqx.field(static=True)
    tail_tol: float = eqx.field(static=True)
    max_shift_sd: float = eqx.field(static=True)
    window_width: int = eqx.field(static=True)
    element_rows: int = eqx.field(static=True)
    element_counts: int = eqx.field(static=True)
    log_projection_bound: float = eqx.field(static=True)
    edges: jax.Array
    nodes: jax.Array
    barycentric: jax.Array
    core_rows: jax.Array
    plan: HybridPlan
    row_start: jax.Array
    count_start: jax.Array
    _lower: jax.Array
    _upper: jax.Array
    _logchoose: jax.Array

    def __init__(
        self,
        pop_size: int,
        *,
        corner_size: int = 128,
        resolution: float = 8.0,
        nodes_per_element: int = 32,
        tail_tol: float = 1e-16,
        max_shift_sd: float = 4.0,
    ):
        """Plan support for local square maps with x64 enabled.

        resolution is angular element width times sqrt(2 * pop_size).
        nodes_per_element is the interpolation degree plus one. tail_tol
        bounds each retained binomial row's omitted mass. max_shift_sd bounds
        displacement in binomial standard deviations plus one count.
        """
        for name, value in (
            ("pop_size", pop_size),
            ("corner_size", corner_size),
            ("nodes_per_element", nodes_per_element),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive Python integer")
        if not math.isfinite(resolution) or resolution <= 0:
            raise ValueError("resolution must be finite and positive")
        if not math.isfinite(max_shift_sd) or max_shift_sd < 0 or not 0 < tail_tol < 1:
            raise ValueError("invalid binomial support tolerance or displacement")
        if not jax.config.x64_enabled:
            raise ValueError("Banded requires jax_enable_x64=True")
        self.pop_size, self.resolution = pop_size, float(resolution)
        self.nodes_per_element, self.tail_tol = nodes_per_element, float(tail_tol)
        self.max_shift_sd = float(max_shift_sd)
        m = 2 * pop_size
        b = self.corner_size = min(corner_size, pop_size)
        r = nodes_per_element
        counts = np.arange(m + 1)
        p = counts / m
        lower, upper = _probability_bounds(m, counts, max_shift_sd)
        self._lower, self._upper = jnp.asarray(lower), jnp.asarray(upper)
        edges, interior, barycentric = _interpolation_grid(
            lower, upper, m, b, resolution, r
        )
        self.edges = jnp.asarray(edges)
        self.barycentric = jnp.asarray(barycentric)
        nodes = np.r_[p[:b], interior, p[-b:]]
        self.nodes = jnp.asarray(nodes)
        first = np.arange(m + 1, dtype=np.int32)
        last = first.copy()
        if edges.size:
            groups = edges.size - 1

            def element(q):
                return np.clip(
                    np.searchsorted(edges, q, side="right") - 1, 0, groups - 1
                )

            first[b:-b] = b + r * element(lower[b:-b])
            last[b:-b] = b + r * element(upper[b:-b]) + r - 1
            first[-b:] = last[-b:] = np.arange(nodes.size - b, nodes.size)
        # Interior interpolation nodes are fixed; only the exact count rows move.
        if edges.size:
            row_lower = np.r_[lower[:b], interior, lower[-b:]]
            row_upper = np.r_[upper[:b], interior, upper[-b:]]
        else:
            row_lower, row_upper = lower, upper
        begin, end = _windows(m, row_lower, row_upper, tail_tol)
        self.plan = plan_windows(begin, end, b, first[begin], last[end])
        self.window_width = int(max(end - begin + 1))
        self._logchoose = jnp.asarray(_log_binomial_coefficients(m))
        self.log_projection_bound = -math.inf
        row_start, count_start, self.element_rows, self.element_counts = [], [], 0, 0
        core_rows = np.empty((0, 0))
        if edges.size:
            core_rows = _sample_core_rows(
                m, interior, begin[b:-b], end[b:-b], self.window_width
            )
            # Envelopes for small element-local products R[:, I_g] @ E[I_g, g].
            columns = b + r * np.arange(edges.size - 1)
            # The displacement envelopes are monotone across count indices.
            # Window ends can jump at the corner/core seam, so invert their
            # monotone envelopes to include every contributing row.
            count_start = np.searchsorted(last, columns)
            count_stop = np.searchsorted(first, columns + r)
            row_start = np.searchsorted(np.maximum.accumulate(end), count_start)
            row_stop = np.searchsorted(
                np.minimum.accumulate(begin[::-1])[::-1], count_stop
            )
            self.element_counts = int(np.max(count_stop - count_start))
            self.element_rows = int(np.max(row_stop - row_start))
            variance = np.minimum(
                edges[:-1] * (1 - edges[:-1]), edges[1:] * (1 - edges[1:])
            )
            if r <= m:
                with np.errstate(divide="ignore"):
                    self.log_projection_bound = float(
                        np.max(
                            np.log(2)
                            + 0.5
                            * (gammaln(m + 1) - gammaln(r + 1) - gammaln(m - r + 1))
                            + r * np.log(np.diff(edges) / (4 * np.sqrt(variance)))
                        )
                    )
        self.core_rows = jnp.asarray(core_rows)
        self.row_start = jnp.asarray(row_start, dtype=jnp.int32)
        self.count_start = jnp.asarray(count_start, dtype=jnp.int32)

    def _is_local(self, q):
        return jnp.all((q >= self._lower) & (q <= self._upper))

    def _check_local(self, value, q):
        return eqx.error_if(
            value,
            ~self._is_local(q),
            "frequency map outside the prepared local probability domain; use FFT",
        )

    def _counts(self):
        return self.plan.begin[:, None] + jnp.arange(self.window_width)

    def _bind(self, q):
        b = self.corner_size
        begin, end = self.plan.begin, self.plan.end
        if self.edges.size:
            begin = jnp.concatenate((begin[:b], begin[-b:]))
            end = jnp.concatenate((end[:b], end[-b:]))
            boundary = jnp.concatenate((q[:b], q[-b:]))
        else:
            boundary = q
        counts = begin[:, None] + jnp.arange(self.window_width)
        k = jnp.minimum(counts, self._gene_copies)
        rows = jax.vmap(
            lambda i, lc, v: _binomial_weights(self._gene_copies, i, lc, v[None])[0]
        )(k, self._logchoose[k], boundary)
        rows = jnp.where(counts <= end[:, None], rows, 0)
        if not self.edges.size:
            return None, rows
        rows = jnp.concatenate((rows[:b], self.core_rows, rows[b:]))
        x = q[b:-b]
        g = jnp.clip(
            jnp.searchsorted(self.edges, x, side="right") - 1, 0, self.edges.size - 2
        )
        # Distances in q differ from canonical distances by one common factor.
        # Direct subtraction also gives an exact zero at a stored node.
        diff = x[:, None] - self.nodes[b:-b].reshape(-1, self.nodes_per_element)[g]
        nearest = jnp.argmin(jnp.abs(diff), axis=1)
        hit = jnp.arange(self.nodes_per_element) == nearest[:, None]
        # Multiply the barycentric numerator and denominator by the nearest
        # distance. This removes its pole and preserves the derivative at a root.
        distance = jnp.take_along_axis(diff, nearest[:, None], axis=1)
        terms = self.barycentric * jnp.where(
            hit, 1.0, distance / jnp.where(hit, 1.0, diff)
        )
        return (g, terms / jnp.sum(terms, axis=1, keepdims=True)), rows

    def _encode(self, weights, mass):
        if weights is None:
            return mass
        b = self.corner_size
        g, w = weights
        core = jax.ops.segment_sum(w * mass[b:-b, None], g, self.edges.size - 1)
        return jnp.concatenate((mass[:b], core.ravel(), mass[-b:]))

    def _decode(self, rows, mass):
        return (
            jnp.zeros(self._gene_copies + 1, dtype=mass.dtype)
            .at[self._counts()]
            .add(rows * mass[:, None], mode="drop")
        )

    def _assemble(self, weights, rows):
        plan = self.plan
        if weights is None:
            return plan.assemble_count_rows(rows)
        g, w = weights
        b, r = self.corner_size, self.nodes_per_element

        def tile(element):
            j = self.count_start[element] + jnp.arange(self.element_counts)
            a = jnp.minimum(
                self.row_start[element] + jnp.arange(self.element_rows),
                rows.shape[0] - 1,
            )
            k = j - b
            active = (k >= 0) & (k < g.size) & (g[k] == element)
            basis = jnp.where(active[:, None], w[k], 0)
            slot = j[None, :] - plan.begin[a, None]
            pmf = jnp.where(
                (slot >= 0) & (slot < self.window_width),
                rows[a[:, None], jnp.clip(slot, 0, self.window_width - 1)],
                0,
            )
            return pmf @ basis

        tiles = jax.lax.map(tile, jnp.arange(self.edges.size - 1))

        def block(a, c):
            # Interior columns read a local product. Corner columns select one count.
            elem = jnp.clip((c - b) // r, 0, tiles.shape[0] - 1)
            offset = a - self.row_start[elem]
            projected = jnp.where(
                (offset >= 0) & (offset < self.element_rows),
                tiles[elem, offset, (c - b) % r],
                0,
            )
            count = jnp.where(c < b, c, c + self._gene_copies + 1 - rows.shape[0])
            slot = count - plan.begin[a]
            corner = jnp.where(
                (slot >= 0) & (slot < self.window_width),
                rows[a, jnp.clip(slot, 0, self.window_width - 1)],
                0,
            )
            return jnp.where((c >= b) & (c < rows.shape[0] - b), projected, corner)

        def rectangle(row, height, col, width):
            return block(row + jnp.arange(height)[:, None], col + jnp.arange(width))

        return plan.pack(rectangle)

    def _grouped_expect(self, q, values):
        if values.shape != (self._gene_copies + 1,):
            raise ValueError("Banded requires 2 * pop_size + 1 destination values")
        return self._local_expect(self._check_local(q, q), values)

    def _local_expect(self, q, values):
        weights, rows = self._bind(q)
        result = jnp.sum(rows * values[self._counts()], axis=1)
        if weights is None:
            return result
        b = self.corner_size
        g, w = weights
        core = result[b:-b].reshape(-1, self.nodes_per_element)
        return jnp.concatenate((result[:b], jnp.sum(w * core[g], axis=1), result[-b:]))

    def _grouped_advance(self, q, mass):
        weights, rows = self._bind(self._check_local(q, q))
        return self._decode(rows, self._encode(weights, mass))

    def expect(self, probabilities, values):
        """Apply projected rows, using FFT for rectangular or nonlocal queries."""
        return _expect_queries(self, self._local_expect, probabilities, values)
