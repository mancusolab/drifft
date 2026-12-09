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
means move by at most $d(1+\sqrt{Mp(1-p)})$ copies, where $d$ is
`max_shift_sd` (default 2), for representative frequency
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

### Corrected Toeplitz core

::: drifft.CorrectedToeplitz
    options:
        members: [__init__]

Use `CorrectedToeplitz` to evaluate a finite diagonal–Toeplitz–diagonal
expansion on the same groups. For example, this evaluates the final loss
probability after 100 generations under selection:

```python
import drifft
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
backend = drifft.CorrectedToeplitz(
    pop_size=3_000, corner_size=128, resolution=0.5, order=8,
)
initial = jnp.zeros(6_001).at[1].set(1)
result = drifft.Sequential().advance(
    backend, initial, frequency_map=drifft.Underdominance(0.01), generations=100,
)
loss_probability = result.distribution[0]
```

`order` ranges from 0 to 16. Order 0 uses Gaussian angular bins. Higher orders
add the binomial cumulants, integer-lattice corrections, and Taylor terms for
rounding the source representatives and destination cuts. Each selected source
is recentered on the nearest angular lattice site before the corrections are
applied. The implementation evaluates shared finite convolutions in JAX.
The corner and interface blocks use the same retained binomial rows as
`Banded`. Interior rows with fewer than 16 expected copies of either allele
also use the binomial calculation. All-singleton geometries use `Banded`
throughout. At order 0, the angular coefficients are constant between
recentering switches, so this order is unsuitable for selection sensitivities.

The expansion specifies group probabilities. To return individual counts,
the backend distributes each interior group's change in total mass uniformly
among its counts, retaining the variation within the group from the binomial
row. This convention makes repeated count-space steps agree with the reduced
epoch power. Boundary-group counts retain their binomial values.

Use `Sequential` or `PolynomialKrylov` for holds. `max_shift_sd` controls the
permitted displacement of the binomial mean as for `Banded`. For example, use
`max_shift_sd=4` to cover underdominance of 0.05 at 64,000 gene copies.
Gradients apply within a fixed recentering and row-selection branch. At a
switch, adjacent finite expansions can have different values and derivatives.

`tail_tol` plans the binomial windows and sets the Gaussian scale of the finite
convolution support. The angular core approximates full binomial group
probabilities on its own finite kernel window. Its support can therefore differ
from the count windows retained by `Banded`. Angular truncation, floating-point
error, and condensation contribute additional error. Finite expansions can
produce negative entries or a mass defect.

The default applies the raw expansion. With `match_row_mass=True`, the backend
adds the difference from the retained binomial row total to each interior
diagonal entry. This matches the reference row totals while allowing negative
coefficients. Compare with `Banded` at the same grouping to measure the
combined expansion and window error. A full count-space reference also includes
the error from grouping. See the [kernel construction and count-space lift](../methods/corrected_toeplitz.md) for the equations.

---

::: drifft.BackendErrorReport

::: drifft.ErrorComponent
