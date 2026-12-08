# Numerical backends

Numerical backends evaluate binomial expectations and their transposes. They
provide the numerical representation used by transitions and evolution methods.
All implement the shared [`expect`](#drifft.AbstractTransitionBackend.expect)
contract and inherit [`advance`](#drifft.AbstractTransitionBackend.advance) by
transposition unless they provide a specialized implementation. Concrete classes
document their configuration and numerical limitations.

FFT, NUFFT, Jacobi, and Dense accept `atol` and expose `error_report`. The target is
one-step maximum row L1 error; it is not a total floating-point certificate.
See [accuracy and differentiation](../guide/numerics.md) for gradient targets,
parameter-domain bounds, and the distinction between bounds and budgets.

??? abstract "AbstractTransitionBackend"

    ::: drifft.AbstractTransitionBackend
        options:
            members: [expect, advance, error_report]

---

::: drifft.FFT
    options:
        members: [__init__]

---

::: drifft.NUFFT
    options:
        members: [__init__]

---

::: drifft.Jacobi
    options:
        members: [__init__]

---

::: drifft.Dense
    options:
        members: [__init__]

---

## Experimental grouped evolution

::: drifft.Banded
    options:
        members: [__init__]

For example, evolve mass starting at one derived copy for 100 generations:

```python
import drifft
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
backend = drifft.Banded(pop_size=3_000, corner_size=128, resolution=0.5, tail_tol=1e-12)
initial = jnp.zeros(6_001).at[1].set(1)
result = drifft.Sequential().advance(
    backend, initial, frequency_map=drifft.Neutral(), generations=100,
)
```

The singleton boundary groups preserve individual source counts near loss and
fixation. Each interior group shares the binomial row at its representative
count. Rows retain a fixed count window with omitted probability at most
`tail_tol` in exact arithmetic. The implementation sums the retained
coefficients without clipping or renormalizing. Grouping can bias the neutral
mean even with negligible tail loss. Check the statistic of interest under
smaller `resolution`, larger `corner_size`, and against an independent reference.
`error_report` is `None` because there is no total one-step accuracy target.

For square frequency-map models the implementation checks that representative
means move by at most $2+2\sqrt{Mp(1-p)}$ copies for representative frequency
$p$ and $M=2N$. Adjacent offspring probabilities within a group must differ by
at most $2/M$. A map outside these limits raises. For explicit probabilities,
local square grids use grouped rows, and other queries use FFT. Derivatives of
explicit queries apply within the selected branch. Rectangular demographic
boundaries use FFT by default or the supplied `boundary_backend_factory`.

A constant-size hold groups incoming mass, advances it in condensed coordinates,
and applies the representative rows to recover individual count probabilities
on the final generation. Source mass enters after each generation. Segregating
holds discard endpoint hits at each step. Both `Sequential` and
`PolynomialKrylov` use this representation. Rational Krylov holds require a
structured nonsymmetric shifted solver and are currently unsupported.

---

::: drifft.BackendErrorReport

::: drifft.ErrorComponent
