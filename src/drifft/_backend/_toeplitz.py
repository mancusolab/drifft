"""Finite lattice-corrected diagonal–Toeplitz–diagonal core actions."""

import math
from collections import defaultdict

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.fft import next_fast_len
from scipy.special import eval_hermitenorm, ndtr

from ._angular import angular_coefficients

# Close to a count boundary the angular expansion parameter is large.
# The enclosing backend uses direct binomial rows for these sources.
MIN_CORE_COPIES = 16.0


def _kernel_recipe(copies, order):
    """Collect source monomials by destination power and shared Hermite kernel.

    For delta the destination rounding and s the source rounding, the mth
    derivative of He_l*phi contributes (-1)^r delta^r s^(m-r) He_(l+m)*phi
    divided by r!(m-r)!. Phi contributes the opposite sign and index m-1.
    Store powers of epsilon*c to keep the row polynomials well scaled.
    """
    eps = 1 / math.sqrt(copies)
    terms = defaultdict(float)
    # Hermite index -1 denotes the Gaussian CDF. Its zeroth derivative is
    # handled separately from its higher derivatives in the kernel table.
    terms[0, 0, 0, -1] = 1.0
    for n, power, degree, coefficient in (
        (0, 0, -1, -1.0),
        *angular_coefficients(order),
    ):
        for m in range(int(n == 0), order - n + 1):
            for r in range(m + 1):
                terms[power, m - r, r, degree + m] += (
                    coefficient
                    * eps ** (n - power)
                    * (-1) ** r
                    / (math.factorial(r) * math.factorial(m - r))
                )
    monomials = sorted({(c, s) for c, s, _, _ in terms})
    channels = sorted({(r, degree) for _, _, r, degree in terms})
    row = {key: i for i, key in enumerate(monomials)}
    col = {key: j for j, key in enumerate(channels)}
    weights = np.zeros((len(monomials), len(channels)))
    for (c, s, r, degree), value in terms.items():
        weights[row[c, s], col[r, degree]] = value
    return np.asarray(monomials), np.asarray(channels), weights


class ToeplitzPlan(eqx.Module):
    """Fixed angular lattice and endpoint kernels for the corrected interior."""

    copies: int = eqx.field(static=True)
    order: int = eqx.field(static=True)
    spacing: float = eqx.field(static=True)
    origin: int = eqx.field(static=True)
    grid_size: int = eqx.field(static=True)
    edge_sites: jax.Array
    edge_powers: jax.Array
    monomials: jax.Array
    recipe: jax.Array
    dest_powers: jax.Array
    kernel_indices: jax.Array
    kernels: jax.Array

    def __init__(self, copies, cuts, reps, resolution, order, *, tail_tol=1e-12):
        """Prepare the midpoint lattice and finite convolution support outside JIT."""
        if len(cuts) != len(reps) + 1 or len(reps) == 0:
            raise ValueError("Toeplitz core requires one more cut than source groups")
        self.copies = copies
        self.order = order
        # Re-embed coarse groups on a finer auxiliary lattice to keep both
        # Taylor displacements <= 1/4. Empty lattice cells cost no coefficients.
        self.spacing = min(0.5, max(resolution, 2 / math.sqrt(copies)))
        cut_counts = np.asarray(cuts, dtype=np.float64) - 0.5
        angles = np.sqrt(copies) * np.arctan2(
            2 * cut_counts - copies, 2 * np.sqrt(cut_counts * (copies - cut_counts))
        )
        sites = np.rint(angles / self.spacing - 0.5).astype(np.int32)
        delta = angles - self.spacing * (sites + 0.5)
        self.origin = int(sites[0])
        self.grid_size = int(sites[-1] - sites[0] + 1)
        self.edge_sites = jnp.asarray(sites - self.origin)
        self.edge_powers = jnp.asarray(delta[:, None] ** np.arange(order + 1))
        monomials, channels, recipe = _kernel_recipe(copies, order)
        self.monomials = jnp.asarray(monomials, dtype=jnp.int32)
        self.recipe = jnp.asarray(recipe)
        self.dest_powers = jnp.asarray(channels[:, 0], dtype=jnp.int32)
        # A finite offset window for the localized Gaussian/Hermite residual.
        # tail_tol controls the Gaussian scale; it is not an all-orders bound.
        radius = math.ceil(
            (math.sqrt(-2 * math.log(tail_tol)) + 3 + 0.5 * math.sqrt(order))
            / self.spacing
        )
        z = self.spacing * (np.arange(-radius, radius + 1) + 0.5)
        phi = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
        # Subtract the unit step analytically, avoiding cancellation in 1-Phi.
        gaussian = np.where(z < 0, ndtr(-np.abs(z)), -ndtr(-np.abs(z)))
        degrees, indices = np.unique(channels[:, 1], return_inverse=True)
        self.kernel_indices = jnp.asarray(indices, dtype=jnp.int32)
        kernels = [
            gaussian if degree == -1 else eval_hermitenorm(degree, z) * phi
            for degree in degrees
        ]
        # Reverse each correlation stencil for linear convolution. All terms
        # with a shared Hermite degree use the same short real kernel.
        self.kernels = jnp.asarray(np.stack(kernels)[:, ::-1].copy())

    def bind(self, probabilities):
        """Recenter the source on the nearest angular site and bind row polynomials."""
        active = (
            self.copies * jnp.minimum(probabilities, 1 - probabilities)
            >= MIN_CORE_COPIES
        )
        q = jnp.where(active, probabilities, 0.5)
        angle = math.sqrt(self.copies) * jnp.arctan2(
            2 * q - 1, 2 * jnp.sqrt(q * (1 - q))
        )
        site = jnp.rint(angle / self.spacing).astype(jnp.int32)
        residual = angle - self.spacing * site
        scaled_cot = (1 - 2 * q) / (2 * jnp.sqrt(self.copies * q * (1 - q)))
        powers = range(self.order + 1)
        cp = jnp.stack([scaled_cot**i for i in powers], axis=1)
        sp = jnp.stack([residual**i for i in powers], axis=1)
        coefficients = (
            cp[:, self.monomials[:, 0]] * sp[:, self.monomials[:, 1]]
        ) @ self.recipe
        source = site - self.origin
        # Each unit CDF jump belongs to the interval with lower < site <= upper.
        step_group = jnp.searchsorted(self.edge_sites, source, side="left") - 1
        return ToeplitzCore(
            self.edge_sites,
            self.edge_powers,
            self.dest_powers,
            self.kernel_indices,
            self.kernels,
            coefficients,
            source,
            step_group,
            active,
            self.grid_size,
        )


class ToeplitzCore(eqx.Module):
    """Source-dependent diagonal factors and the shared finite convolution bank."""

    edge_sites: jax.Array
    edge_powers: jax.Array
    dest_powers: jax.Array
    kernel_indices: jax.Array
    kernels: jax.Array
    coefficients: jax.Array
    source: jax.Array
    step_group: jax.Array
    active: jax.Array
    grid_size: int = eqx.field(static=True)

    def expect(self, values):
        """Apply destination differences, Toeplitz correlations, and source factors."""
        jumps = jnp.concatenate((-values[:1], values[:-1] - values[1:], values[-1:]))
        grid = jnp.zeros(
            (self.grid_size, self.edge_powers.shape[1]), dtype=values.dtype
        )
        grid = grid.at[self.edge_sites].add(self.edge_powers * jumps[:, None])
        width = self.kernels.shape[1]
        length = self.grid_size + width - 1
        fft_size = next_fast_len(length, real=True)
        # Transform each destination power and Hermite kernel once. Zero padding
        # gives the full linear convolution, including source sites beyond the
        # core; trimming the FFT padding keeps exactly the chosen finite support.
        grid_spectra = jnp.fft.rfft(grid.T, n=fft_size)
        kernel_spectra = jnp.fft.rfft(self.kernels, n=fft_size)
        spectra = grid_spectra[self.dest_powers] * kernel_spectra[self.kernel_indices]
        output = jnp.fft.irfft(spectra, n=fft_size).T[:length]
        # The full convolution extends on both sides of the destination lattice.
        # A centered source outside this extended grid has zero residual kernel.
        position = self.source + width // 2
        gathered = output.at[position].get(
            mode="fill", fill_value=0, wrap_negative_indices=False
        )
        baseline = values.at[self.step_group].get(
            mode="fill", fill_value=0, wrap_negative_indices=False
        )
        return jnp.where(
            self.active, baseline + jnp.sum(self.coefficients * gathered, axis=1), 0
        )

    def advance(self, mass):
        """Apply the exact transpose of the same finite DTE representation."""
        return jax.linear_transpose(self.expect, jnp.zeros_like(mass))(mass)[0]
