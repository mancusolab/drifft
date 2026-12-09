"""Plan and apply dense boundary blocks and a row-dependent interior band."""

# pattern: Functional Core
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


class _Block(NamedTuple):
    """Smallest rectangular envelope of one corner/interface support."""

    row: int
    col: int
    height: int
    width: int


class _Band(eqx.Module):
    """Padded row windows with implicit destination indices."""

    coefficients: jax.Array
    starts: jax.Array
    incoming: jax.Array
    incoming_width: int = eqx.field(static=True)

    def expect(self, values):
        """Gather destination values in the stored column window of each row."""
        cols = self.starts[:, None] + jnp.arange(self.coefficients.shape[1])
        return jnp.sum(self.coefficients * values[cols], axis=1)

    def advance(self, mass):
        """Accumulate each destination's mass from its incident band entries."""
        size, width = self.coefficients.shape
        if width == 0:
            return jnp.zeros_like(mass)
        if self.incoming_width > 2 * width:
            # Widely separated source rows make a gather per destination costly.
            cols = self.starts[:, None] + jnp.arange(width)
            return jnp.zeros_like(mass).at[cols].add(self.coefficients * mass[:, None])

        rows = self.incoming[:, None] + jnp.arange(self.incoming_width)
        safe_rows = jnp.minimum(rows, size - 1)
        slots = jnp.arange(size)[:, None] - self.starts[safe_rows]
        valid = (rows < size) & (slots >= 0) & (slots < width)
        weights = self.coefficients[safe_rows, jnp.clip(slots, 0, width - 1)]
        return jnp.sum(jnp.where(valid, weights * mass[safe_rows], 0), axis=1)


class Hybrid(eqx.Module):
    """Condensed expectation operator with its matched forward action."""

    lower_corner: jax.Array
    upper_corner: jax.Array
    core: _Band
    interfaces: tuple[jax.Array, ...]
    blocks: tuple[_Block, ...] = eqx.field(static=True)

    def forward_band(self, lower, upper):
        """Pack the forward matrix H.T with its diagonal at slot lower."""
        corner = self.lower_corner.shape[0]
        core_size = self.core.coefficients.shape[0]
        right = corner + core_size
        band = jnp.zeros((right + corner, lower + upper + 1), self.lower_corner.dtype)

        def insert(target, row, col, weights):
            rows = row + jnp.arange(weights.shape[0])[:, None]
            cols = col + jnp.arange(weights.shape[1])
            return target.at[cols, lower + rows - cols].set(
                weights, unique_indices=True
            )

        band = insert(band, 0, 0, self.lower_corner)
        band = insert(band, right, right, self.upper_corner)
        band = insert(
            band, corner, corner + self.core.starts[:, None], self.core.coefficients
        )
        for block, weights in zip(self.blocks, self.interfaces, strict=True):
            band = insert(band, block.row, block.col, weights)
        return band

    def _apply(self, vector, transpose):
        corner = self.lower_corner.shape[0]
        upper = vector.size - corner
        core = vector[corner:upper]
        core_out = self.core.advance(core) if transpose else self.core.expect(core)
        left = self.lower_corner.T if transpose else self.lower_corner
        right = self.upper_corner.T if transpose else self.upper_corner
        out = jnp.concatenate(
            (left @ vector[:corner], core_out, right @ vector[upper:])
        )
        for block, weights in zip(self.blocks, self.interfaces, strict=True):
            rows = slice(block.row, block.row + block.height)
            cols = slice(block.col, block.col + block.width)
            if transpose:
                out = out.at[cols].add(weights.T @ vector[rows])
            else:
                out = out.at[rows].add(weights @ vector[cols])
        return out

    def expect(self, values):
        """Multiply by H in group coordinates."""
        return self._apply(values, False)

    def advance(self, mass):
        """Multiply by H.T in group coordinates."""
        return self._apply(mass, True)


class HybridPlan(eqx.Module):
    """Fixed supports for direct aggregation of retained binomial count windows."""

    membership: jax.Array
    begin: jax.Array
    end: jax.Array
    starts: jax.Array
    incoming: jax.Array
    incoming_width: int = eqx.field(static=True)
    lower_bandwidth: int = eqx.field(static=True)
    upper_bandwidth: int = eqx.field(static=True)
    band_width: int = eqx.field(static=True)
    corner: int = eqx.field(static=True)
    blocks: tuple[_Block, ...] = eqx.field(static=True)

    def aggregate(self, rows, row_indices, starts, width):
        """Accumulate selected PMF rows directly into consecutive group columns."""
        counts = self.begin[row_indices, None] + jnp.arange(rows.shape[1])
        groups = self.membership[jnp.minimum(counts, self.membership.size - 1)]
        slots = groups - starts
        valid = (counts <= self.end[row_indices, None]) & (slots >= 0)
        slots = jnp.where(valid, slots, width)
        target = jnp.zeros((counts.shape[0], width), dtype=rows.dtype)
        return target.at[jnp.arange(counts.shape[0])[:, None], slots].add(
            rows[row_indices], mode="drop"
        )

    def assemble(self, rows: jax.Array) -> Hybrid:
        """Assemble a hybrid operator for one-hot membership."""

        def aggregate(row, height, starts, width):
            return self.aggregate(rows, slice(row, row + height), starts, width)

        return self.pack(aggregate)

    def pack(self, aggregate) -> Hybrid:
        """Fill all planned blocks from a row-window coefficient evaluator."""
        core = self.starts.size
        corner = self.corner
        upper = corner + core
        core_operator = _Band(
            aggregate(corner, core, corner + self.starts[:, None], self.band_width),
            self.starts,
            self.incoming,
            self.incoming_width,
        )
        return Hybrid(
            lower_corner=aggregate(0, corner, 0, corner),
            upper_corner=aggregate(upper, corner, upper, corner),
            core=core_operator,
            interfaces=tuple(
                aggregate(b.row, b.height, b.col, b.width) for b in self.blocks
            ),
            blocks=self.blocks,
        )


def plan_hybrid(
    membership: np.ndarray, begin: np.ndarray, end: np.ndarray, corner: int
) -> HybridPlan:
    """Plan group-space storage from ordered membership and inclusive count windows."""
    return plan_windows(
        membership, begin, end, corner, membership[begin], membership[end]
    )


def plan_windows(membership, begin, end, corner, first, last):
    """Plan compact blocks from inclusive reduced-column envelopes."""
    length = begin.size
    upper = length - corner
    regions = ((0, corner), (corner, upper), (upper, length))
    blocks = []
    for row, stop in regions:
        for col, limit in regions:
            if row == col or row == stop or col == limit:
                continue
            active = np.flatnonzero((first[row:stop] < limit) & (last[row:stop] >= col))
            if active.size:
                lo, hi = row + int(active[0]), row + int(active[-1]) + 1
                start = max(col, int(first[lo:hi].min()))
                finish = min(limit, int(last[lo:hi].max()) + 1)
                blocks.append(_Block(lo, start, hi - lo, finish - start))

    size = upper - corner
    starts = np.clip(first[corner:upper] - corner, 0, size)
    stops = np.clip(last[corner:upper] + 1 - corner, 0, size)
    width = int((stops - starts).max(initial=0))
    # Bound padding inside the core while retaining every occupied column.
    starts = np.minimum(starts, size - width)
    # Invert the row envelopes once on the host. The stored coefficient window
    # can contain padding, whose entries must also be transposed consistently.
    incoming = np.full(size, size, dtype=np.int32)
    incoming_stop = np.zeros(size, dtype=np.int32)
    for i, start in enumerate(starts):
        cols = slice(start, start + width)
        incoming[cols] = np.minimum(incoming[cols], i)
        incoming_stop[cols] = i + 1
    incoming_width = int((incoming_stop - incoming).max(initial=0))
    lower_bandwidth = upper_bandwidth = max(0, corner - 1)
    if width:
        offsets = np.arange(size) - starts
        lower_bandwidth = max(lower_bandwidth, int(offsets.max()))
        upper_bandwidth = max(upper_bandwidth, width - 1 - int(offsets.min()))
    for block in blocks:
        lower_bandwidth = max(lower_bandwidth, block.row + block.height - 1 - block.col)
        upper_bandwidth = max(upper_bandwidth, block.col + block.width - 1 - block.row)
    return HybridPlan(
        lower_bandwidth=lower_bandwidth,
        upper_bandwidth=upper_bandwidth,
        membership=jnp.asarray(membership, dtype=jnp.int32),
        begin=jnp.asarray(begin, dtype=jnp.int32),
        end=jnp.asarray(end, dtype=jnp.int32),
        starts=jnp.asarray(starts, dtype=jnp.int32),
        incoming=jnp.asarray(incoming),
        incoming_width=incoming_width,
        band_width=width,
        corner=corner,
        blocks=tuple(blocks),
    )
