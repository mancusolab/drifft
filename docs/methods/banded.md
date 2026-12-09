# Projected Banded transitions

Banded approximates a local Wright–Fisher transition by interpolating **binomial
rows in offspring probability**. This gives a compact matrix for repeated
generations at one population size. The Schiffels–Durbin example uses it
with Sequential for constant-size holds and FFT at interval boundaries.
[Sample likelihood example](../examples/schiffels_durbin.md)

## One generation

Let $M=2N$ be the number of gene copies and $q_i$ the offspring allele
probability for parental count $i$. The exact row has entries
$P_{ij}=\binom{M}{j}q_i^j(1-q_i)^{M-j}$. The first and last
`corner_size` counts each keep their own binomial row evaluated at $q_i$.
For the other counts, the backend partitions the probability range into
elements. Their edges are equally spaced in the angle $2\arcsin\sqrt q$,
giving finer probability resolution near the endpoints. Each element has
`nodes_per_element` Chebyshev roots in **probability**.

Write $R$ for the matrix of binomial rows at the corner probabilities and
interior nodes, with each row truncated to its planned count window.
The encoder $E$ has one row per parental count. A corner row selects its
matching row of $R$. An interior row contains barycentric interpolation weights
only for the element containing $q_i$. Then $\widetilde P=ER$. The weights
sum to one in exact arithmetic and can be negative. If the interpolation grid
would use as many nodes as there are counts, the encoder is the identity and
the backend evaluates the retained count rows directly.

## Constant-size holds

For a column vector of count probabilities $v_0$ and $g\ge1$ generations
with a fixed frequency map, let $C=RE$. Associativity gives

$$
(\widetilde P^T)^g v_0 = R^T(C^T)^{g-1}E^T v_0.
$$

The first operation, $E^T v_0$, collects mass in node coordinates. Each
application of $C^T$ advances that reduced state. The final $R^T$ returns
mass to the count grid. A single generation needs only the encoder and decoder.

The reduced matrix is banded because a retained binomial row reaches a local
window of counts, and each such count contributes only to its own corner node
or to the nodes of one nearby element. Sequential and polynomial Krylov apply
the interior row windows, corner blocks, and the blocks connecting them
directly. Rational Krylov packs all three into one band and factors
$I+\tau(I-C^T)$ with partial pivoting. It reuses the factors for each new
right-hand side in a basis construction. An affine source contributes a
separate coordinate and leaves the population bandwidth unchanged.
[Krylov power methods](jacobi_krylov.md)

## Parameter changes and accuracy

Population size, element edges, interpolation nodes, and allowed count windows
are fixed at construction. Changing selection or mutation changes $q_i$, the
encoder weights, the corner rows, and hence $C$. The same geometry can be
reused while the map stays within its prepared displacement envelope.
An interior count can move between elements, so derivatives in the map
parameters are piecewise smooth. [Backend API](../api/backends.md#projected-banded-evolution)

Smaller `resolution` gives narrower elements, and `nodes_per_element`
sets the polynomial degree plus one. The backend reports the logarithm of its
one-step interpolation bound as `log_projection_bound`. Separately,
`tail_tol` controls omitted probability per binomial row. For an interpolated
row, the tail contribution to its L1 error is bounded by
$\mathrm{tail\_tol}\sum_a |E_{ia}|$. For a long hold, check the final observable
under finer settings. [Numerical accuracy guide](../guide/numerics.md)
