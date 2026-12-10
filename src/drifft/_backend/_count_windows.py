"""Binomial count windows and rectangular FFT queries for reduced evolution."""

import math

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import binom

from .fft import FFT


def _probability_bounds(copies, counts, max_shift_sd):
    """Cover the local map envelope, including either float64 grid evaluation."""
    p = counts.astype(float) / copies
    radius = max_shift_sd * (1 + np.sqrt(copies * p * (1 - p))) / copies
    lower = np.maximum(0.0, p - radius)
    upper = np.minimum(1.0, p + radius)
    if max_shift_sd == 0:
        # XLA may lower i/M to i*(1/M). Both represent neutral drift.
        reciprocal_grid = np.clip(counts * (1.0 / copies), 0.0, 1.0)
        lower = np.minimum(lower, reciprocal_grid)
        upper = np.maximum(upper, reciprocal_grid)
    return lower, upper


def _windows(copies, lower, upper, tolerance):
    """Bound both omitted tails throughout each representative's local q interval."""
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
    return begin, end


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


def _expect_queries(geometry, local_expect, probabilities, values):
    """Use the backend's grouped model for local square queries and FFT elsewhere."""
    probabilities = jnp.asarray(probabilities, dtype=jnp.float64)
    values = jnp.asarray(values, dtype=jnp.float64)
    if probabilities.ndim != 1 or values.shape != (geometry._gene_copies + 1,):
        raise ValueError(
            "expect requires a probability vector and 2 * pop_size + 1 destination values"
        )
    if probabilities.shape != (geometry._gene_copies + 1,):
        return _fft_expect(geometry.pop_size, probabilities, values)
    return jax.lax.cond(
        geometry._is_local(probabilities),
        lambda: local_expect(probabilities, values),
        lambda: _fft_expect(geometry.pop_size, probabilities, values),
    )
