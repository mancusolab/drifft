"""[`Transition`][drifft.Transition] operations driven by frequency maps."""

# pattern: Functional Core; pure operations over a prepared transition backend.
from functools import partial
from typing import Literal, final

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx

from ._backend import AbstractTransitionBackend, Banded
from ._backend._hard_banded import HardBanded
from ._frequency import AbstractFrequencyMap
from ._solve import (
    ExpectedVisitsResult,
    _equilibrium_distribution,
    _solve_expected_visits,
)


@final
class Transition(eqx.Module):
    r"""A reusable backend combined with a frequency map or explicit probabilities.

    Given source-row probability $q_i$ and $M=2N$ for diploid destination size
    $N$ (`backend.pop_size`),

    $$P_{ij} = \binom{M}{j} q_i^j (1-q_i)^{M-j}.$$

    The backend controls how $P$ is represented and evaluated.

    Segregating operations restrict the kernel to interior allele counts and
    discard endpoint mass. Source and destination states each form a complete,
    ordered diploid allele-count grid.
    """

    backend: AbstractTransitionBackend
    frequency_map: AbstractFrequencyMap | None
    _probabilities: jax.Array | None
    source_pop_size: int = eqx.field(static=True)

    def __init__(
        self,
        backend: AbstractTransitionBackend,
        frequency_map: AbstractFrequencyMap | None = None,
        *,
        source_pop_size: int | None = None,
        probabilities: jax.Array | None = None,
    ) -> None:
        r"""Bind a frequency map or explicit probabilities to prepared geometry.

        For a frequency map $q$, source-row probabilities are $q_i=q(i/M_s)$,
        where $M_s$ is `2 * source_pop_size`. Explicit probabilities supply
        the $q_i$ directly.

        Reuses the backend without rebuilding geometry.

        **Arguments:**

        - `backend`: Prepared destination backend.
        - `frequency_map`: [`AbstractFrequencyMap`][drifft.AbstractFrequencyMap]; mutually exclusive with `probabilities`.
        - `source_pop_size`: Positive integer diploid source size. Defaults to
          `backend.pop_size` for a map. For explicit rows, inferred as
          `(len(probabilities) - 1) // 2`. If supplied, requires
          `2 * source_pop_size + 1` rows.
        - `probabilities`: Optional vector of offspring allele probabilities in
          `[0, 1]`, with odd length at least three; converted to float64. Entry
          $i$ corresponds to source allele count $i$. Probabilities need not be
          monotone, and endpoint probabilities need not be zero and one.

        **Raises:**

        `ValueError` for ambiguous configuration or invalid source dimensions or
        probability shape or map-output structure, shape, or dtype;
        `TypeError` for an invalid backend or frequency-map type.

        Finiteness and probability ranges are caller preconditions, not checked
        here. Enable JAX x64 before preparing the backend. For derivatives through
        explicit probabilities, compute them inside the differentiated function.
        """
        if not isinstance(backend, AbstractTransitionBackend):
            raise TypeError("backend must be an AbstractTransitionBackend")
        if (frequency_map is None) == (probabilities is None):
            raise ValueError("Provide exactly one of frequency_map or probabilities")
        if frequency_map is not None and not isinstance(
            frequency_map, AbstractFrequencyMap
        ):
            raise TypeError(
                "frequency_map must be an AbstractFrequencyMap; wrap functions in FrequencyMap"
            )
        self.backend = backend
        self.frequency_map = frequency_map
        self._probabilities = (
            None
            if probabilities is None
            else jnp.asarray(probabilities, dtype=jnp.float64)
        )
        if self._probabilities is not None and (
            self._probabilities.ndim != 1
            or self._probabilities.size < 3
            or self._probabilities.size % 2 == 0
        ):
            raise ValueError(
                "probabilities must be a vector of odd length at least three"
            )
        if source_pop_size is not None and (
            isinstance(source_pop_size, bool)
            or not isinstance(source_pop_size, int)
            or source_pop_size < 1
        ):
            raise ValueError("source_pop_size must be a Python integer >= 1")
        if self._probabilities is None:
            self.source_pop_size = (
                backend.pop_size if source_pop_size is None else source_pop_size
            )
            spec = jax.ShapeDtypeStruct((self.source_size(),), jnp.float64)
            output = eqx.filter_eval_shape(
                lambda mapping, frequencies: mapping.apply(frequencies),
                frequency_map,
                spec,
            )
            if not isinstance(output, jax.ShapeDtypeStruct):
                raise ValueError("frequency_map must return a single float64 array")
            if output.shape != spec.shape:
                raise ValueError(
                    "frequency_map must return one probability per source frequency"
                )
            if output.dtype != spec.dtype:
                raise ValueError("frequency_map must return float64 probabilities")
        else:
            rows = self._probabilities.size
            self.source_pop_size = (
                (rows - 1) // 2 if source_pop_size is None else source_pop_size
            )
            if source_pop_size is not None and 2 * source_pop_size + 1 != rows:
                raise ValueError("source_pop_size must match the probability vector")

    def dest_size(self) -> int:
        r"""Number of destination states (columns of the transition matrix $P$).

        Each column represents a destination allele count. For diploid
        destination size $N_d$, there are $2N_d+1$ columns, from zero copies
        (loss) to $2N_d$ copies (fixation).

        **Arguments:**

        None.

        **Returns:**

        The number of columns in $P$, as a Python integer.
        """
        return self.backend._gene_copies + 1

    def source_size(self) -> int:
        r"""Number of source states (rows of the transition matrix $P$).

        Each row represents a source allele count. For diploid source size
        $N_s$, there are $2N_s+1$ rows, including loss and fixation. With
        explicit probabilities, each supplied probability defines one row.

        **Arguments:**

        None.

        **Returns:**

        The number of rows in $P$, as a Python integer.
        """
        return 2 * self.source_pop_size + 1

    @property
    def probabilities(self) -> jax.Array:
        r"""Current float64 source probabilities, shape `(source_size(),)`.

        Evaluates the bound map on each access, or returns the explicit rows
        with their supplied length.
        """
        if self._probabilities is not None:
            return self._probabilities
        assert self.frequency_map is not None
        size = self.source_size()
        frequencies = jnp.arange(size, dtype=jnp.float64) / (size - 1)
        return self.frequency_map.apply(frequencies)

    def _actions(self):
        """Use the local grouped operator for square grouped frequency-map models."""
        if (
            isinstance(self.backend, (Banded, HardBanded))
            and self.frequency_map is not None
            and self.source_pop_size == self.backend.pop_size
        ):
            return self.backend._grouped_expect, self.backend._grouped_advance
        return self.backend.expect, self.backend.advance

    @eqx.filter_jit
    def expect(self, values: jax.Array, *, segregating: bool = False) -> jax.Array:
        r"""Compute destination-value expectations at each source state.

        For destination values $v$, return

        $$ (Pv)_i = \sum_j P_{ij}v_j. $$

        With `segregating=True`, return $Qv$, where $Q$ restricts $P$ to
        interior source and destination counts. Endpoint values are zero;
        expectations are not conditioned on survival.

        !!! example "Example: Expected allele count"

            ```python
            # For each current count, find the expected allele count next generation.
            counts = jnp.arange(transition.dest_size())
            expected_counts = transition.expect(counts)
            ```

        **Arguments:**

        - `values`: Finite real vector of length `dest_size()`,
          or `dest_size() - 2` when segregating. Converted to float64;
          signed entries are supported.
        - `segregating`: Use interior states with endpoint values fixed to zero.

        **Returns:**

        A float64 vector of length `source_size()`, or `source_size() - 2` when
        segregating. No survival conditioning.

        **Raises:**

        `ValueError` for incompatible input shapes or a nonboolean flag.
        """
        if not isinstance(segregating, bool):
            raise ValueError("segregating must be a Python bool")
        values = jnp.asarray(values, dtype=jnp.float64)
        expect, _ = self._actions()
        if segregating:
            if values.shape != (self.dest_size() - 2,):
                raise ValueError(
                    "segregating values must match the destination interior"
                )
            expectations = expect(self.probabilities, jnp.pad(values, (1, 1)))
            return expectations[1:-1]
        return expect(self.probabilities, values)

    @eqx.filter_jit
    def advance(
        self, distribution: jax.Array, *, segregating: bool = False
    ) -> jax.Array:
        r"""Propagate source mass by one generation.

        For source mass $p$, return

        $$ (P^T p)_j = \sum_i P_{ij}p_i. $$

        With `segregating=True`, return $Q^T p$, where $Q$ restricts $P$ to
        interior source and destination counts. Mass reaching an endpoint
        is discarded without renormalization.

        !!! example "Example: Offspring from a singleton"

            ```python
            # Starting with one copy, find the probability of each count next generation.
            initial = jnp.zeros(transition.source_size()).at[1].set(1)
            next_distribution = transition.advance(initial)
            ```

        **Arguments:**

        - `distribution`: Finite real vector of length `source_size()`,
          or `source_size() - 2` when segregating. Converted to float64;
          signed entries are supported.
        - `segregating`: Discard endpoint hits after the transition.

        **Returns:**

        A float64 vector of length `dest_size()`, or `dest_size() - 2` when
        segregating. No renormalization occurs.

        **Raises:**

        `ValueError` for incompatible input shapes or a nonboolean flag.
        """
        distribution = jnp.asarray(distribution, dtype=jnp.float64)
        if not isinstance(segregating, bool):
            raise ValueError("segregating must be a Python bool")
        size = self.source_size() - (2 if segregating else 0)
        if distribution.shape != (size,):
            raise ValueError(
                f"distribution must have {size} entries "
                f"for the {'interior' if segregating else 'full'} source grid"
            )
        _, advance = self._actions()
        if segregating:
            propagated = advance(self.probabilities, jnp.pad(distribution, (1, 1)))
            return propagated[1:-1]
        return advance(self.probabilities, distribution)

    def as_lineax(self, *, segregating: bool = False) -> lx.FunctionLinearOperator:
        r"""Expose the expectation operation as a Lineax operator.

        The operator acts as $v \mapsto Pv$, and its transpose acts as
        $p \mapsto P^T p$. With `segregating=True`, both actions use the
        interior kernel $Q$ in place of $P$.

        **Arguments:**

        - `segregating`: Exclude endpoint states when true; defaults to false.

        **Returns:**

        A rectangular `lineax.FunctionLinearOperator` from destination values to source
        expectations. Its transpose advances mass. No symmetry or definiteness tags
        are attached.

        **Raises:**

        `ValueError` for incompatible dimensions or a nonboolean flag.
        """
        if not isinstance(segregating, bool):
            raise ValueError("segregating must be a Python bool")
        size = (
            self.backend._gene_copies - 1
            if segregating
            else self.backend._gene_copies + 1
        )
        return lx.FunctionLinearOperator(
            partial(self.expect, segregating=segregating),
            jax.ShapeDtypeStruct((size,), jnp.float64),
        )

    @eqx.filter_jit
    def expected_visits(
        self,
        *,
        solver: Literal["gmres", "bicgstab"] = "gmres",
        rtol: float = 1e-9,
        atol: float = 1e-11,
        max_steps: int = 2000,
        restart: int = 50,
        throw: bool = True,
    ) -> ExpectedVisitsResult:
        r"""Compute interior visits from one copy, including the initial generation.

        For the square interior kernel $Q$, solve

        $$ (I-Q^T)u=e_1, \qquad u=\sum_{t=0}^{\infty}(Q^T)^t e_1. $$

        Here $e_1$ places unit mass at allele count one, and $u_i$ is the
        expected number of visits to interior count $i$. The $t=0$ term
        includes the initial generation. Finite visits require eventual
        endpoint hitting; mutation does not restore discarded trajectories.

        !!! example "Example: Visits from a singleton"

            ```python
            result = transition.expected_visits()
            visits = result.visits
            ```

        **Arguments:**

        - `solver`: `"gmres"` (default) or `"bicgstab"`.
        - `rtol`: Nonnegative relative tolerance; default `1e-9`.
        - `atol`: Nonnegative absolute tolerance; default `1e-11`.
          Both tolerances must be finite and at least one must be positive.
        - `max_steps`: Positive iteration limit; default 2000 (outer steps for GMRES).
        - `restart`: Positive GMRES subspace size; default 50, capped at the number
          of interior states. Validated but unused for BiCGStab.
        - `throw`: Raise on numerical failure by default. False returns the
          candidate and diagnostics; under vmap, true may fail the whole batch.

        **Returns:**

        An [`ExpectedVisitsResult`][drifft.ExpectedVisitsResult] with float64 `visits` of length
        `dest_size() - 2`, plus convergence diagnostics.

        **Raises:**

        `ValueError` for a nonsquare transition or invalid solver controls.
        Runtime errors for failed solves, nonfinite output, or rejected residuals
        with `throw=True`.

        !!! warning "Numerical limitations"

            With `throw=False`, check `converged` before using visits; under vmap,
            check each result. Visits stop at the first endpoint
            hit, even with mutation. Long absorption times can amplify backend
            errors despite convergence; check [numerical accuracy](../guide/numerics.md).
            Global differentiability of solves is not certified.
        """
        if self.source_size() != self.dest_size():
            raise ValueError("expected_visits requires a square transition")
        return _solve_expected_visits(
            self.as_lineax(segregating=True),
            solver=solver,
            rtol=rtol,
            atol=atol,
            max_steps=max_steps,
            restart=restart,
            throw=throw,
        )

    @eqx.filter_jit
    def equilibrium_distribution(
        self,
        *,
        solver: Literal["gmres", "bicgstab"] = "gmres",
        rtol: float = 1e-10,
        atol: float = 1e-12,
        max_steps: int = 2000,
        restart: int = 100,
    ) -> jax.Array:
        r"""Compute the full-grid stationary distribution of a square transition.

        The normalized fixed point satisfies $P^T\pi=\pi$ and
        $\sum_i\pi_i=1$. The caller must choose a process with a unique
        stationary distribution, such as a neutral process with both directional
        mutation rates strictly between zero and one.

        !!! example "Example: Start a history under a separate ancestral process"

            ```python
            ancestral = drifft.Transition(
                drifft.FFT(model.demography.initial_pop_size),
                drifft.Mutation(forward_rate=1e-3, backward_rate=2e-3),
            )
            result = model.advance(ancestral.equilibrium_distribution())
            ```

        **Arguments:**

        - `solver`: Nonsymmetric linear solver, either `"gmres"` or `"bicgstab"`.
        - `rtol`, `atol`: Finite, nonnegative relative and absolute solve
          tolerances. At least one must be positive.
        - `max_steps`: Positive iteration limit. GMRES counts restart cycles.
        - `restart`: Maximum basis size per GMRES cycle, capped at the state
          dimension. BiCGStab ignores this positive integer.

        **Returns:**

        A float64 vector of length `source_size()` including loss and fixation.
        All entries must be finite. Mass error, the magnitude of any negative
        entry, and the maximum absolute stationarity residual must each be at
        most `atol + rtol`. Entries retain their computed values.

        **Raises:**

        `ValueError` for a rectangular transition or invalid solver controls.
        Numerical failure or a rejected candidate raises at runtime. Under
        `vmap`, a failed member can raise for the whole batch.
        """
        if self.source_size() != self.dest_size():
            raise ValueError("equilibrium_distribution requires a square transition")
        return _equilibrium_distribution(
            self.as_lineax(),
            solver=solver,
            rtol=rtol,
            atol=atol,
            max_steps=max_steps,
            restart=restart,
        )

    @eqx.filter_jit
    def equilibrium_spectrum(
        self,
        singleton_mutation_rate: float | jax.Array,
        *,
        solver: Literal["gmres", "bicgstab"] = "gmres",
        rtol: float = 1e-9,
        atol: float = 1e-11,
        max_steps: int = 2000,
        restart: int = 50,
    ) -> jax.Array:
        r"""Compute the equilibrium count spectrum under constant singleton input.

        With diploid size $N$, per-copy rate $\mu$, and interior kernel $Q$,
        the spectrum satisfies $x=Q^T x+2N\mu e_1$. Finite expected visits
        before loss or fixation are a precondition.

        **Arguments:**

        - `singleton_mutation_rate`: Finite, nonnegative scalar rate per gene
          copy per generation. New mutations enter at count one.
        - `solver`: Nonsymmetric linear solver, either `"gmres"` or `"bicgstab"`.
        - `rtol`, `atol`: Finite, nonnegative relative and absolute solve
          tolerances. At least one must be positive.
        - `max_steps`: Positive iteration limit. GMRES counts restart cycles.
        - `restart`: Maximum basis size per GMRES cycle, capped at the state
          dimension. BiCGStab ignores this positive integer.

        **Returns:**

        A float64 vector of length `source_size() - 2`. Entry zero is the
        expected mass at count one. The sum is the total segregating mass.

        **Raises:**

        `ValueError` for a nonscalar rate, rectangular transition, or invalid
        solver controls. An invalid rate value, failed occupation solve, or
        nonfinite spectrum raises at runtime.
        """
        rate = jnp.asarray(singleton_mutation_rate, dtype=jnp.float64)
        if rate.shape != ():
            raise ValueError("singleton_mutation_rate must be scalar")
        rate = eqx.error_if(
            rate,
            ~jnp.isfinite(rate) | (rate < 0),
            "singleton_mutation_rate must be finite and nonnegative",
        )
        visits = self.expected_visits(
            solver=solver, rtol=rtol, atol=atol, max_steps=max_steps, restart=restart
        ).visits
        spectrum = (2 * self.source_pop_size * rate) * visits
        return eqx.error_if(
            spectrum, ~jnp.all(jnp.isfinite(spectrum)), "Nonfinite equilibrium spectrum"
        )
