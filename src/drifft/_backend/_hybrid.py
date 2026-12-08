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


class Hybrid(eqx.Module):
    """Condensed expectation operator with its matched forward action."""

    lower_corner: jax.Array
    upper_corner: jax.Array
    core_band: jax.Array
    interfaces: tuple[jax.Array, ...]
    blocks: tuple[_Block, ...] = eqx.field(static=True)
    starts: jax.Array
    incoming: jax.Array
    incoming_width: int = eqx.field(static=True)

    def _apply(self, vector, transpose):
        corner = self.lower_corner.shape[0]
        size, width = self.core_band.shape
        upper = corner + size
        core = vector[corner:upper]
        indices = jnp.arange(size)
        if size and width:
            if transpose and self.incoming_width <= 2 * width:
                # Each output collects contributions from a short source interval.
                # Clamp row/slot indices only for the gather; mask invalid lanes.
                rows = self.incoming[:, None] + jnp.arange(self.incoming_width)
                safe_rows = jnp.clip(rows, 0, size - 1)
                slots = indices[:, None] - self.starts[safe_rows]
                valid = (rows < size) & (slots >= 0) & (slots < width)
                weights = self.core_band[safe_rows, jnp.clip(slots, 0, width - 1)]
                core_out = jnp.sum(jnp.where(valid, weights * core[safe_rows], 0), 1)
            else:
                cols = self.starts[:, None] + jnp.arange(width)
                if transpose:
                    # Widely separated rows can hit one destination. Scatter bounds
                    # work by the number of stored entries even in that case.
                    core_out = (
                        jnp.zeros_like(core)
                        .at[cols]
                        .add(self.core_band * core[:, None], mode="drop")
                    )
                else:
                    core_out = jnp.sum(
                        self.core_band * core[jnp.minimum(cols, size - 1)], 1
                    )
        else:
            core_out = jnp.zeros_like(core)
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
    band_width: int = eqx.field(static=True)
    corner: int = eqx.field(static=True)
    blocks: tuple[_Block, ...] = eqx.field(static=True)

    def assemble(self, rows: jax.Array) -> Hybrid:
        """Sum binomial count probabilities directly into their retained blocks."""

        def aggregate(row, height, starts, width):
            if width == 0 or height == 0:
                return jnp.zeros((height, width), dtype=rows.dtype)
            row_slice = slice(row, row + height)
            counts = self.begin[row_slice, None] + jnp.arange(rows.shape[1])
            groups = self.membership[jnp.minimum(counts, self.membership.size - 1)]
            slots = groups - starts
            valid = (counts <= self.end[row_slice, None]) & (slots >= 0)
            # Off-block or padded entries are dropped by the scatter.
            slots = jnp.where(valid, slots, width)
            target = jnp.zeros((height, width), dtype=rows.dtype)
            return target.at[jnp.arange(height)[:, None], slots].add(
                rows[row_slice], mode="drop"
            )

        core = self.starts.size
        corner = self.corner
        upper = corner + core
        return Hybrid(
            aggregate(0, corner, 0, corner),
            aggregate(upper, corner, upper, corner),
            aggregate(corner, core, corner + self.starts[:, None], self.band_width),
            tuple(aggregate(b.row, b.height, b.col, b.width) for b in self.blocks),
            self.blocks,
            self.starts,
            self.incoming,
            self.incoming_width,
        )


def plan_hybrid(
    membership: np.ndarray, begin: np.ndarray, end: np.ndarray, corner: int
) -> HybridPlan:
    """Plan group-space storage from ordered membership and inclusive count windows."""
    length = begin.size
    upper = length - corner
    first, last = membership[begin], membership[end]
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
    return HybridPlan(
        jnp.asarray(membership, dtype=jnp.int32),
        jnp.asarray(begin, dtype=jnp.int32),
        jnp.asarray(end, dtype=jnp.int32),
        jnp.asarray(starts, dtype=jnp.int32),
        jnp.asarray(incoming),
        incoming_width,
        width,
        corner,
        tuple(blocks),
    )
