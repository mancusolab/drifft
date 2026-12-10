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

## Projected Banded evolution

See the [Banded theory chapter](../methods/banded.md) for the encoder, reduced
power, and error controls.

::: drifft.Banded
    options:
      members: false

```python
import drifft
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
backend = drifft.Banded(32_000, resolution=8, nodes_per_element=32)
mass = jnp.zeros(64_001).at[1].set(1)
result = drifft.Sequential().advance(
    backend, mass, frequency_map=drifft.Underdominance(0.05), generations=100
)
```

Each interior source count interpolates binomial laws at continuous Chebyshev
nodes in offspring probability. The first and last `corner_size` counts use
their own mapped binomial laws. If the projection would use at least as many
nodes as counts, Banded uses an identity encoder and retained binomial rows.

For encoder $E$ and retained binomial rows $R$, the reduced transition is
$C=RE$. One generation uses $ER$ and $t$ generations use $E C^{t-1} R$.
Signed interpolation weights enter both the encoder and reduced band assembly.
Reported probabilities are reconstructed on the full count grid.

The element edges cover the fixed displacement envelope and stay fixed during
differentiation. The allowed shift at source frequency $p$ is
`max_shift_sd` times $(1+\sqrt{M p(1-p)})/M$ for $M$ copies.
Prepared Banded epochs require the map to stay within this envelope.
For a one-generation `Transition`, rectangular grids or any probability outside
the envelope trigger FFT for the whole action, whether probabilities come from a
frequency map or are supplied explicitly. Selection and mutation gradients are piecewise smooth within
elements. Exact roots use a removable-pole formula and an element boundary
selects the interval on its right, except at the last edge.

`resolution` specifies angular **element width** times $\sqrt M$.
`tail_tol` bounds omitted mass per binomial row. The natural logarithm
of the one-step interpolation bound is available as `log_projection_bound`;
floating-point and tail errors are additional.

One prepared Banded epoch can be solved with any of the three evolution methods.
Sequential and PolynomialKrylov apply the compact corner and core blocks directly.
RationalKrylov packs those blocks into diagonals at solve time and reuses one
pivoted band LU per basis construction. For $n$ nodes and lower and upper bandwidths
$l,u$, factor storage is $O(n(2l+u+1))$. An affine source is handled separately
and does not widen the band.
