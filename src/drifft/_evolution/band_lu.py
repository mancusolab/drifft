"""Pivoted general-band LU for the reduced Wright–Fisher resolvent."""

# pattern: Functional Core
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx


class _BandLU(NamedTuple):
    """Step-local row swaps and multipliers, plus the widened upper factor."""

    pivots: jax.Array
    multipliers: jax.Array
    upper: jax.Array
    valid: jax.Array

    def solve(self, rhs, *, transpose=False):
        """Apply the stored elimination and triangular factors in either order."""
        lower_width = self.multipliers.shape[1]
        upper_width = self.upper.shape[1] - 1

        if transpose:

            def substitute(window, args):
                row, incoming = args
                value = window[0] / row[0]
                return jnp.append(window[1:] - row[1:] * value, incoming), value

            padded = jnp.pad(rhs, (0, upper_width + 1))
            _, reduced = jax.lax.scan(
                substitute,
                padded[: upper_width + 1],
                (self.upper, padded[upper_width + 1 :]),
            )

            def undo(following, args):
                pivot, multipliers, value = args
                window = jnp.append(value - multipliers @ following, following)
                swapped = window.at[0].set(window[pivot]).at[pivot].set(window[0])
                return swapped[:-1], swapped[-1]

            first, rest = jax.lax.scan(
                undo,
                jnp.zeros(lower_width, rhs.dtype),
                (self.pivots, self.multipliers, reduced),
                reverse=True,
            )
            # Step k finalizes entry k + lower_width after undoing the row swap.
            return jnp.concatenate((first, rest))[: rhs.size]

        def eliminate(window, args):
            pivot, multipliers, incoming = args
            value = window[pivot]
            swapped = window.at[pivot].set(window[0])
            tail = swapped[1:] - multipliers * value
            return jnp.concatenate((tail, incoming[None])), value

        padded = jnp.pad(rhs, (0, lower_width + 1))
        _, reduced = jax.lax.scan(
            eliminate,
            padded[: lower_width + 1],
            (self.pivots, self.multipliers, padded[lower_width + 1 :]),
        )

        def substitute(following, args):
            row, value = args
            x = (value - row[1:] @ following) / row[0]
            return jnp.concatenate((x[None], following))[:upper_width], x

        return jax.lax.scan(
            substitute,
            jnp.zeros(upper_width, rhs.dtype),
            (self.upper, reduced),
            reverse=True,
        )[1]


def factor_band(rows, lower):
    """Factor row bands with diagonal at slot lower, using partial pivoting.

    Entry (i, j) occupies rows[i, lower + j - i]. Padding must be zero.
    At step k the panel covers rows k..k+l and columns k..k+l+u. Row
    pivoting can add l upper diagonals. After elimination just one original
    row enters the panel. No global row permutation or dense matrix is needed.
    """
    width = rows.shape[1]
    i = jnp.arange(lower + 1)[:, None]
    slot = lower + jnp.arange(width) - i
    panel = jnp.where(slot < width, rows[i, jnp.minimum(slot, width - 1)], 0)
    incoming = jnp.pad(rows[lower + 1 :], ((0, lower + 1), (0, 0)))

    def step(panel, fresh):
        pivot = jnp.argmax(jnp.abs(panel[:, 0]))
        top = panel[pivot]
        rest = panel.at[pivot].set(panel[0])[1:]
        ok = (top[0] != 0) & jnp.isfinite(top[0])
        multipliers = rest[:, 0] / jnp.where(ok, top[0], 1)
        updated = rest[:, 1:] - multipliers[:, None] * top[None, 1:]
        next_panel = jnp.concatenate(
            (jnp.pad(updated, ((0, 0), (0, 1))), fresh[None, :])
        )
        return next_panel, (pivot, multipliers, top, ok)

    _, (pivots, multipliers, upper, ok) = jax.lax.scan(step, panel, incoming)
    return _BandLU(pivots, multipliers, upper, jnp.all(ok))


class BandedEpochOperator(lx.AbstractLinearOperator):
    """Forward reduced operator with an optional affine source coordinate.

    The band stores the forward population action after endpoint killing.
    """

    band: jax.Array
    lower: int = eqx.field(static=True)
    source: jax.Array | None
    transposed: bool = eqx.field(static=True, default=False)

    def mv(self, vector):
        """Apply the population band and the optional homogeneous coordinate."""
        pop = vector if self.source is None else vector[:-1]
        cols = (
            jnp.arange(pop.size)[:, None] + jnp.arange(self.band.shape[1]) - self.lower
        )
        cols = jnp.clip(cols, 0, pop.size - 1)  # Padding coefficients are zero.
        if not self.transposed:
            result = jnp.sum(self.band * pop[cols], axis=1)
        else:
            result = jnp.zeros_like(pop).at[cols].add(self.band * pop[:, None])
        if self.source is None:
            return result
        if self.transposed:
            return jnp.append(result, vector[-1] + self.source @ pop)
        return jnp.append(result + self.source * vector[-1], vector[-1])

    def transpose(self):
        """Transpose both the population and affine blocks."""
        return BandedEpochOperator(
            self.band, self.lower, self.source, not self.transposed
        )

    def in_structure(self):
        """Shape of a state in the reduced epoch coordinates."""
        return jax.ShapeDtypeStruct(
            (self.band.shape[0] + int(self.source is not None),), self.band.dtype
        )

    out_structure = in_structure

    def as_matrix(self):
        """Explicit dense reference for inspection."""
        size, width = self.band.shape
        rows = jnp.arange(size)[:, None]
        cols = rows + jnp.arange(width) - self.lower
        matrix = (
            jnp.zeros((size, size), self.band.dtype)
            .at[rows, cols]
            .set(
                self.band, mode="drop", wrap_negative_indices=False, unique_indices=True
            )
        )
        if self.source is not None:
            matrix = jnp.pad(matrix, ((0, 1), (0, 1)))
            matrix = matrix.at[:-1, -1].set(self.source).at[-1, -1].set(1)
        return matrix.T if self.transposed else matrix

    def shifted_solve(self, shift):
        """Factor once, eliminating the affine scalar outside the band."""
        rows = (-shift * self.band).at[:, self.lower].add(1 + shift)
        factors = factor_band(rows, self.lower)

        def solve(rhs):
            vector = rhs if self.source is None else rhs[:-1]
            if self.source is not None and not self.transposed:
                vector = vector + shift * self.source * rhs[-1]
            x = factors.solve(vector, transpose=self.transposed)
            if self.source is not None:
                scalar = rhs[-1]
                if self.transposed:
                    scalar = scalar + shift * (self.source @ x)
                x = jnp.append(x, scalar)
            return x, factors.valid & jnp.all(jnp.isfinite(x))

        return solve


@lx.is_diagonal.register(BandedEpochOperator)
@lx.is_tridiagonal.register(BandedEpochOperator)
@lx.is_lower_triangular.register(BandedEpochOperator)
@lx.is_upper_triangular.register(BandedEpochOperator)
@lx.is_symmetric.register(BandedEpochOperator)
@lx.is_positive_semidefinite.register(BandedEpochOperator)
@lx.is_negative_semidefinite.register(BandedEpochOperator)
def _no_tags(operator):
    return False


@lx.conj.register(BandedEpochOperator)  # Population operators are real.
@lx.linearise.register(BandedEpochOperator)
def _linearise(operator):
    return operator


@lx.materialise.register(BandedEpochOperator)
def _materialise(operator):
    return lx.MatrixLinearOperator(operator.as_matrix())
