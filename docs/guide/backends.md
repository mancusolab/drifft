# Choosing numerical algorithms

Choose a **backend** to represent one generation and an **evolution method**
to apply it across an interval. Start with FFT and Sequential; consider
alternatives when time or memory becomes a limitation.

## Backends

Backends prepare grids and weights for fixed population sizes and numerical
settings. Reuse them while changing selection, mutation, or the initial
distribution.

| Backend | When to use it |
| --- | --- |
| [`FFT`](../api/backends.md#drifft.FFT) | Default for one-generation transitions and Sequential evolution. |
| [`NUFFT`](../api/backends.md#drifft.NUFFT) | When retained FFT geometry is too large; trades storage for computation. |
| [`Jacobi`](../api/backends.md#drifft.Jacobi) | For reduced-state evolution with Krylov across long constant-size intervals. |
| [`Banded`](../api/backends.md#drifft.Banded) | Experimental fixed-group evolution for local frequency maps, with compact reduced Sequential and PolynomialKrylov powers. |
| [`CorrectedToeplitz`](../api/backends.md#drifft.CorrectedToeplitz) | Experimental corrected angular convolutions on the Banded groups. Compare orders on the same geometry. |
| [`Dense`](../api/backends.md#drifft.Dense) | As an independent binomial reference for small populations. |

For one generation, pass a backend instance to [`Transition`](../api/transitions.md#drifft.Transition):

```python
import jax
import jax.numpy as jnp
import drifft

jax.config.update("jax_enable_x64", True)
selection = drifft.AdditiveSelection(s=0.02)
backend = drifft.FFT(pop_size=64)
transition = drifft.Transition(backend, frequency_map=selection)
initial = jnp.zeros(transition.source_size()).at[1].set(1.0)
after_one_generation = transition.advance(initial)
```

Replace [`FFT`](../api/backends.md#drifft.FFT) with [`NUFFT`](../api/backends.md#drifft.NUFFT) to change the representation without
changing the selection model or state layout. Backends and [`Demography`](../api/demography.md#drifft.Demography) both
accept diploid population sizes. A size of $N$ gives $2N+1$ allele-count states.

`pop_size`, `source_pop_size`, and [`Demography.pop_sizes`](../api/demography.md#drifft.Demography) count diploid
individuals. Backend factories receive diploid sizes. Hypergeometric sampling
also uses diploid individuals for both `pop_size` and `sample_size`, with
$2N+1$ population states and $2m+1$ sample states for diploid sizes $N$ and $m$.
The sampling theory uses $n=2m$ for the number of sampled copies.

Explicit [`Transition(probabilities=...)`](../api/transitions.md#drifft.Transition) vectors represent complete diploid
source grids: they require an odd number of entries, at least three. Entry $i$
is the offspring allele probability from source count $i$; the probabilities
need not be monotone or have absorbing endpoints. For arbitrary evaluation
points, use `backend.expect(probabilities, values)` or
`backend.advance(probabilities, distribution)` directly.

!!! warning "Jacobi reduced assembly"

    FFT, NUFFT, and Dense support arbitrary valid frequency maps. Jacobi uses reduced coordinates for supported maps in Sequential and Krylov.
    Sequential falls back to ordinary transitions for other map structures. Reduced assembly supports
    a restricted family of selection and mutation maps within configured parameter
    bounds; check the [Jacobi API](../api/backends.md#drifft.Jacobi) before using it.

## Evolution methods

Evolution methods control repeated application of the represented transition.
They are configured separately from the backend:

| Method | When to use it |
| --- | --- |
| [`Sequential`](../api/methods.md#drifft.Sequential) | Default: applies the transition each generation. Supports higher-order derivatives. |
| [`PolynomialKrylov`](../api/methods.md#drifft.PolynomialKrylov) | To approximate long intervals using operator applications, without shifted linear solves. Works with FFT or NUFFT for custom frequency maps. |
| [`RationalKrylov`](../api/methods.md#drifft.RationalKrylov) | To approximate long intervals using shifted solves. Pair with Jacobi to perform these solves in reduced coordinates. |

For a population history, pass a backend **factory** to `history.prepare`,
then bind the resulting geometry to a frequency map and method instance.
Continuing the example above:

```python
history = drifft.Demography(pop_sizes=[64, 32, 64], generations=[100, 100])
geometry = history.prepare(backend_factory=drifft.FFT)
model = drifft.DemographicTransition(
    geometry,
    frequency_map=selection,
    method=drifft.Sequential(),
)
result = model.advance(initial)
```

To use reduced-state evolution within intervals and FFT at size changes:

```python
reduced_geometry = history.prepare(
    backend_factory=drifft.Jacobi,
    boundary_backend_factory=drifft.FFT,
)
reduced_model = drifft.DemographicTransition(
    reduced_geometry,
    frequency_map=selection,
    method=drifft.RationalKrylov(dimension=40),
)
reduced_result = reduced_model.advance(initial)
```

`dimension` limits the Krylov basis size; `rtol` and `atol` control its
power-approximation acceptance criterion. These settings do not control
backend error. Krylov methods support first-order sensitivities, but their
input-dependent projections do not provide the matched transpose required by
`model.expect()`.

RationalKrylov also accepts FFT, NUFFT, and Dense, using shifted solves in
population coordinates. Banded and CorrectedToeplitz support Sequential and PolynomialKrylov. Neither Krylov method guarantees a speedup
or falls back to Sequential on failure. See the [method API](../api/methods.md)
for controls and the [Schiffels–Durbin example](../examples/schiffels_durbin.md)
for a larger Jacobi/RationalKrylov calculation.

## Compare configurations

Validate the final statistic and its gradients with the [accuracy checks](numerics.md).
Measure [setup, compilation, and warm execution](numerics.md#memory-and-timing)
separately. The [computational overview](../methods/overview.md) explains how
backend and evolution-method approximations combine.
