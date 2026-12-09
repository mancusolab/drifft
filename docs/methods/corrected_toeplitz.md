# Corrected Toeplitz transitions

`CorrectedToeplitz` approximates the interior of the fixed-group transition used
by `Banded`. Both use the same integer representative in each source group and
the same count cuts between destination groups. For $M$ copies, mapped source
probability $p_i$, and cuts $k_j$, the target interior entry is

$$
H_{ij}=F_{k_{j+1}}(p_i)-F_{k_j}(p_i),\qquad
F_k(p)=\Pr\{\operatorname{Bin}(M,p)<k\}.
$$

## Kernel construction

Write $\theta(p)=2\arcsin\sqrt p$, $c=\cot\theta(p)$, and
$z=\sqrt M[\theta((k-1/2)/M)-\theta(p)]$. To first order the CDF is

$$
F_k(p)\approx \Phi(z)+\frac{c}{6\sqrt M}(z^2+2)\varphi(z).
$$

Higher orders use the Bernoulli cumulants and the midpoint lattice correction.
The host coefficient generator collects terms in the probabilists' Hermite
basis using rational arithmetic. The order supplied to the backend limits the
**total** degree of the angular expansion and the source/cut displacement
expansion. This is an asymptotic series. Increasing the order is an empirical
accuracy check for a given geometry and process.

Source locations and half-count cuts are rounded to sites on an auxiliary
angular lattice. With the integer source displacement removed, the remaining
shift can be expanded around a shared kernel argument. Expanding powers of
the residual cut-minus-source displacement gives separate destination and
source factors. Between these factors are Toeplitz kernels depending only
on the lattice offset. This permits one shared bank of linear convolutions for
all source rows, even when selected source centers lie outside the core.

An expectation first differences destination values at group edges. The CDF's
unit step is applied separately, leaving localized Gaussian and Hermite kernels
for the convolutions. Each distinct edge power and each distinct Hermite
kernel gets one forward real FFT. Zero padding implements linear convolution
over the extended output grid. Source factors weight the results gathered at the
recentered sites. Forward mass propagation uses the transpose of this same
linear operation. The angular residual has a finite convolution window, while
the direct binomial rows retain their own count windows.

## From group mass to counts

Let $A$ be the count-by-group membership matrix, $R$ the Banded representative
rows in count space, and $U$ the group-by-count averaging map. Thus $UA=I$.
If $H$ is the condensed operator with its corrected interior, the effective
representative rows in count space satisfy

$$
\widehat R = R + (H-RA)U,\qquad \widehat R A=H.
$$

Only interior destination groups receive a correction. Singleton boundary
groups already have the desired binomial totals. Values with zero mean within
each destination group retain their original binomial expectations. After
$t\ge1$ generations, a column of count-space mass is propagated by
$\widehat R^\mathsf{T}(H^\mathsf{T})^{t-1}A^\mathsf{T}$. This is also the
result of iterating the backend's public one-generation action. Source input
and endpoint killing use the same epoch machinery as `Banded`.

With `match_row_mass=True`, the diagonal of the angular core receives the
difference between its retained binomial and approximate row totals before
the count-space lift. This option controls row mass. Accuracy of other
observables, positivity, and sensitivity accuracy require separate checks.

See the [backend API](../api/backends.md#drifft.CorrectedToeplitz) for model
controls, boundary fallback rules, and a runnable example.
