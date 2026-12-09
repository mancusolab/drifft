"""Fixed-representative binomial rows for hybrid condensed Wright–Fisher powers."""

# pattern: Functional Core
import math
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import binom

from ._base import AbstractTransitionBackend
from ._binomial import _binomial_weights
from ._hybrid import HybridPlan, plan_hybrid
from .fft import FFT


def _groups(copies, corner, resolution):
    """Bin the interior in angular frequency, preserving singleton count boundaries."""
    counts = np.arange(copies + 1)
    # Below the smallest angular count spacing every count is already distinct.
    if resolution <= 2 / math.sqrt(copies):
        return counts.astype(np.int32), counts.astype(np.int32)
    interior = counts[corner : copies + 1 - corner]
    angle = np.arcsin(2 * interior / copies - 1)
    bins = np.rint(angle * (math.sqrt(copies) / resolution))
    group_starts = np.concatenate(
        (
            counts[:corner],
            interior[np.r_[True, bins[1:] != bins[:-1]]],
            counts[copies + 1 - corner :],
        )
    )
    group_ends = np.r_[group_starts[1:], copies + 1] - 1
    # Break midpoint ties towards the central count, respecting reflection.
    midpoints = group_starts + group_ends
    representatives = (midpoints + (midpoints < copies)) // 2
    membership = np.repeat(np.arange(group_starts.size), group_ends - group_starts + 1)
    return membership.astype(np.int32), representatives.astype(np.int32)


def _windows(copies, representatives, tolerance, max_shift_sd):
    """Bound both omitted tails throughout each representative's local q interval."""
    p = representatives.astype(float) / copies
    radius = max_shift_sd * (1 + np.sqrt(copies * p * (1 - p))) / copies
    lower = np.maximum(0.0, p - radius)
    upper = np.minimum(1.0, p + radius)
    # Quantiles select initial candidates. Survival functions then check the
    # actual upper tails without subtracting nearly equal floating-point values.
    guess = max(tolerance / 2, np.finfo(float).eps)
    begin = binom.ppf(guess, copies, lower).astype(np.int32)
    end = binom.isf(guess, copies, upper).astype(np.int32)
    while True:
        low = binom.cdf(begin - 1, copies, lower)
        high = binom.sf(end, copies, upper)
        if not (np.isfinite(low).all() and np.isfinite(high).all()):
            raise ValueError("nonfinite binomial tail during Banded preparation")
        left = low > tolerance / 2
        right = high > tolerance / 2
        if not (left.any() or right.any()):
            break
        begin -= left
        end += right
    return lower, upper, begin, end


def _log_binomial_coefficients(copies):
    """Compute a symmetric count-indexed log coefficient table for all windows."""
    # Store one log binomial coefficient per count, shared across all rows.
    k = np.arange(1, copies // 2 + 1, dtype=np.float64)
    increments = np.log((copies - k + 1) / k)
    # Sum short blocks independently: a single cumsum loses accuracy as its
    # accumulator grows to O(M), especially on hosts with 64-bit longdouble.
    left = np.zeros(copies // 2 + 1)
    total = correction = 0.0
    for start in range(0, copies // 2, 64):
        block = increments[start : start + 64]
        left[start + 1 : start + block.size + 1] = total + np.cumsum(block)
        delta = math.fsum(block) - correction
        updated = total + delta
        correction = (updated - total) - delta
        total = updated
    return np.r_[left, left[-2::-1]]


@jax.jit(static_argnums=0)
def _fft_expect(pop_size, probabilities, values):
    """Prepare the rectangular or nonlocal FFT fallback once per compiled signature."""
    with jax.ensure_compile_time_eval():
        backend = FFT(pop_size)
    return backend.expect(probabilities, values)


@final
class Banded(AbstractTransitionBackend):
    """Experimental fixed-group binomial approximation with compact reduced powers.

    Groups of neighboring counts share a binomial row evaluated at a fixed
    representative. The first and last `corner_size` counts remain singletons.
    The grouping approximates the source frequency even for neutral drift.
    `tail_tol` bounds omitted probability in each representative row; neither
    grouping error nor floating-point error is included in that budget.
    """

    pop_size: int = eqx.field(static=True)
    corner_size: int = eqx.field(static=True)
    resolution: float = eqx.field(static=True)
    tail_tol: float = eqx.field(static=True)
    max_shift_sd: float = eqx.field(static=True)
    window_width: int = eqx.field(static=True)
    representatives: jax.Array
    hybrid_plan: HybridPlan
    _lower: jax.Array
    _upper: jax.Array
    _logchoose: jax.Array

    def __init__(
        self,
        pop_size: int,
        *,
        corner_size: int = 128,
        resolution: float = 0.5,
        tail_tol: float = 1e-12,
        max_shift_sd: float = 2.0,
    ):
        """Prepare count groups and support outside JIT, with JAX x64 enabled.

        `pop_size` counts diploid individuals. `corner_size` is a positive
        count per end, capped at `pop_size` (the middle count then stands
        alone). Positive `resolution` gives angular spacing resolution/sqrt(M)
        for M gene copies. Smaller values refine the interior. `tail_tol` is
        strictly between zero and one. Retained weights are unnormalized.
        `max_shift_sd` multiplies the neutral binomial standard deviation plus one
        count to set the allowed mean displacement. The extra count provides
        room for mutation at either endpoint. Larger values widen the windows.
        """
        if isinstance(pop_size, bool) or not isinstance(pop_size, int) or pop_size < 1:
            raise ValueError("pop_size must be a Python integer >= 1")
        if (
            isinstance(corner_size, bool)
            or not isinstance(corner_size, int)
            or corner_size < 1
        ):
            raise ValueError("corner_size must be a Python integer >= 1")
        if not math.isfinite(resolution) or resolution <= 0:
            raise ValueError("resolution must be finite and positive")
        if not 0 < tail_tol < 1:
            raise ValueError("tail_tol must be in (0, 1)")
        if not math.isfinite(max_shift_sd) or max_shift_sd < 0:
            raise ValueError("max_shift_sd must be finite and nonnegative")
        if not jax.config.x64_enabled:
            raise ValueError("Banded requires jax_enable_x64=True")
        copies = 2 * pop_size
        self.pop_size = pop_size
        self.corner_size = min(corner_size, pop_size)
        self.resolution = float(resolution)
        self.tail_tol = float(tail_tol)
        self.max_shift_sd = float(max_shift_sd)
        membership, reps = _groups(copies, self.corner_size, self.resolution)
        lower, upper, begin, end = _windows(
            copies, reps, self.tail_tol, self.max_shift_sd
        )
        self.hybrid_plan = plan_hybrid(membership, begin, end, self.corner_size)
        self.representatives = jnp.asarray(reps)
        self._lower, self._upper = jnp.asarray(lower), jnp.asarray(upper)
        self.window_width = int(np.max(end - begin + 1))
        self._logchoose = jnp.asarray(_log_binomial_coefficients(copies))

    @property
    def begin(self):
        """First retained count in each binomial row."""
        return self.hybrid_plan.begin

    @property
    def end(self):
        """Last retained count in each binomial row, inclusive."""
        return self.hybrid_plan.end

    @property
    def membership(self):
        """Group index for each original count."""
        return self.hybrid_plan.membership

    def _is_local(self, probabilities):
        """Test the square probability grid against fixed mean and slope limits."""
        reps = probabilities[self.representatives]
        same_group = self.membership[1:] == self.membership[:-1]
        delta = jnp.abs(probabilities[1:] - probabilities[:-1])
        return (
            jnp.all((probabilities >= 0) & (probabilities <= 1))
            & jnp.all((reps >= self._lower) & (reps <= self._upper))
            & jnp.all(~same_group | (delta <= 2 / self._gene_copies))
        )

    def _check_local(self, value, probabilities):
        """Attach the square-grid domain check to a value used by the caller."""
        if probabilities.shape != self.membership.shape:
            raise ValueError("grouped evolution requires the full square source grid")
        return eqx.error_if(
            value,
            ~self._is_local(probabilities),
            "frequency map outside the prepared local probability domain; use FFT",
        )

    def _counts(self):
        return self.begin[:, None] + jnp.arange(self.window_width, dtype=jnp.int32)

    def _rows(self, probabilities):
        counts = self._counts()
        indices = jnp.minimum(counts, self._gene_copies)
        logchoose = self._logchoose[indices]
        copies = self._gene_copies

        def sampled(indices, logc, q):
            """Evaluate one fixed count window at its representative probability."""
            return _binomial_weights(copies, indices, logc, q[None])[0]

        rows = jax.vmap(sampled)(
            indices, logchoose, probabilities[self.representatives]
        )
        return jnp.where(counts <= self.end[:, None], rows, 0.0)

    def _sample_rows(self, probabilities):
        """Return retained representative rows padded with zeros to a static width."""
        probabilities = jnp.asarray(probabilities, dtype=jnp.float64)
        return self._rows(self._check_local(probabilities, probabilities))

    def _encode(self, mass):
        """Sum full count-space mass into the fixed source groups."""
        return jax.ops.segment_sum(mass, self.membership, self.representatives.size)

    def _decode(self, rows, state):
        """Distribute grouped mass back to individual counts through the last step."""
        return (
            jnp.zeros(self.membership.shape, dtype=state.dtype)
            .at[self._counts()]
            .add(rows * state[:, None], mode="drop")
        )

    def _row_expect(self, rows, values):
        return jnp.sum(rows * values[self._counts()], axis=1)[self.membership]

    def _grouped_expect(self, probabilities, values):
        """Apply grouped rows on a square count grid, checking the map domain."""
        values = jnp.asarray(values, dtype=jnp.float64)
        if values.shape != self.membership.shape:
            raise ValueError("Banded requires 2 * pop_size + 1 destination values")
        return self._row_expect(self._sample_rows(probabilities), values)

    def _grouped_advance(self, probabilities, distribution):
        """Apply the matched transpose of grouped_expect on a square count grid."""
        mass = jnp.asarray(distribution, dtype=jnp.float64)
        if mass.shape != self.membership.shape:
            raise ValueError("Banded requires 2 * pop_size + 1 source masses")
        return self._decode(self._sample_rows(probabilities), self._encode(mass))

    def expect(self, probabilities, values):
        """Group local square probabilities; use FFT for other source queries.

        For representative count r and p=r/M, the supported mean displacement
        is at most max_shift_sd * (1 + sqrt(M p (1-p))) copies. Adjacent probabilities within
        a group may differ by at most 2/M. Explicit queries outside this domain
        and rectangular source grids use FFT. The inherited forward action
        transposes the chosen representation.
        """
        return _expect_queries(self, self._local_expect, probabilities, values)

    def _local_expect(self, probabilities, values):
        return self._row_expect(self._rows(probabilities), values)


def _expect_queries(geometry, local_expect, probabilities, values):
    """Use the backend's grouped model for local square queries and FFT elsewhere."""
    probabilities = jnp.asarray(probabilities, dtype=jnp.float64)
    values = jnp.asarray(values, dtype=jnp.float64)
    if probabilities.ndim != 1 or values.shape != geometry.membership.shape:
        raise ValueError(
            "expect requires a probability vector and 2 * pop_size + 1 destination values"
        )
    if probabilities.shape != geometry.membership.shape:
        return _fft_expect(geometry.pop_size, probabilities, values)
    return jax.lax.cond(
        geometry._is_local(probabilities),
        lambda: local_expect(probabilities, values),
        lambda: _fft_expect(geometry.pop_size, probabilities, values),
    )
