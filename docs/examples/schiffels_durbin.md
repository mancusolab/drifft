# Sample likelihoods under a Schiffels–Durbin history

Compute a sample allele-count likelihood by averaging hypergeometric sampling
probabilities over the population distribution. For population count $J$,
$M$ population gene copies, and a sample of $n$ copies without replacement,

$$
L(k)=\Pr(K=k)=\sum_{j=0}^{M}\Pr(J=j)
\frac{\binom jk\binom{M-j}{n-k}}{\binom Mn}.
$$

For sites ascertained as segregating in the sample, use

$$
L(k\mid 1\le K<n)=\frac{L(k)}{\sum_{l=1}^{n-1}L(l)}.
$$

## Model and history

The [bundled history](data/schiffels_durbin.tsv) preserves the values previously
embedded in this example, attributed there to `inferred_demography_5.tsv`.
Its population and original inference settings are undocumented; treat it as
an illustrative input, not a uniquely identified history from the cited papers.

Selection is additive with fitnesses $(1,0.9999,0.9998)$. Recurrent mutation
at $10^{-8}$ in each direction occurs before selection. At the oldest boundary,
55,940 generations ago, the population starts at mutation–selection–drift
equilibrium for 14,448 diploid individuals under that same process.

!!! note "Sample time"

    The example samples 100 gene copies **252 generations ago**, before the
    large recent expansion. Setting `end_time = 0` in the script includes the
    full history with nearest-integer sizes and boundaries. That calculation
    ends at over 51 million gene copies and needs substantially more memory
    and separate numerical validation.

For likelihood gradients with respect to positive mutation rates and selection,
use natural-log parameters as objective inputs and exponentiate them when
constructing the frequency map. The
[log-input likelihood example](selection_sensitivity.md#likelihood-derivatives-for-mutation-and-selection)
shows this on a small history using sequential JVPs. Apply the same pattern to
this prepared history and sampling operator. This can improve forward-sensitivity
scaling, but weak effects still need reference or finite-difference checks;
log inputs alone do not certify gradient accuracy.

## Calculation

Banded with Sequential was the fastest configuration measured for this history
on CPU. The full likelihood calculation took **121.9 s on the first run** and
**48.3 s warm**, including ancestral equilibrium, propagation, and sampling.
[Compare methods and timings](../benchmarks.md#schiffelsdurbin-likelihood-calculation).

The ancestral solve uses restarted GMRES with a 400-vector basis. Sequential
advances each constant-size hold in the reduced Banded coordinates, and FFT
handles the final generation of each interval. A prepared [HypergeometricSampling](../api/sampling.md) operator
then projects the final population distribution to 100 sampled gene copies.
The complete code, including plotting, is shown below
and available as a [Python script](schiffels_durbin.py).

Sampling geometry depends only on population size, sample size, and accuracy
settings; reuse it across parameter evaluations. The projection and likelihood
arithmetic stay in JAX. Sample-segregating conditioning is applied after sampling,
so its denominator is the probability of a segregating sample.

After [installation](../index.md#installation), run from the repository root:

```bash
uv run --with matplotlib python docs/examples/schiffels_durbin.py
```

To run a standalone copy, save the code as `schiffels_durbin.py` beside a
`data/` directory containing the [demographic table](data/schiffels_durbin.tsv).

```python
"""Compute and plot sample likelihoods for the bundled demographic history."""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import drifft

# Enable float64 before preparing geometry; the numerical backends require it.
jax.config.update("jax_enable_x64", True)

# Bundled example history; see the documentation for provenance limitations.
history_data = np.loadtxt(
    Path(__file__).with_name("data") / "schiffels_durbin.tsv",
    delimiter="\t",
    skiprows=1,
)
raw_time, raw_ne = history_data.T

# The default run ends before the large recent expansion.
end_time = 252
keep = raw_time >= end_time
# Convert inferred sizes and dates to integer diploid sizes and generation counts.
pop_sizes = np.rint(raw_ne[keep]).astype(int).tolist()
boundaries = np.rint(raw_time[keep]).astype(int)
# Dates decrease toward the present; adjacent differences give positive durations.
generations = (boundaries[:-1] - boundaries[1:]).tolist()
history = drifft.Demography(pop_sizes=pop_sizes, generations=generations)
print(f"History endpoint: {boundaries[-1]} generations ago")

# Composition is ordered: recurrent mutation acts before additive selection here.
frequency_map = drifft.Composition(
    drifft.Mutation(forward_rate=1e-8, backward_rate=1e-8),
    drifft.AdditiveSelection(s=2e-4),
)
# Use projected Banded geometry for holds and FFT at interval boundaries.
geometry = history.prepare(
    backend_factory=drifft.Banded,
    boundary_backend_factory=drifft.FFT,
)
# Advance one generation at a time in the reduced Banded coordinates.
method = drifft.Sequential()
model = drifft.DemographicTransition(
    geometry,
    method=method,
    frequency_map=frequency_map,
)

# Initialize at mutation–selection–drift equilibrium at the oldest population size.
initial = model.equilibrium_distribution(restart=400, rtol=1e-5, atol=1e-13)
result = model.advance(initial)
population_probabilities = result.distribution

# Sample 100 gene copies without replacement from the endpoint population.
sample_size = 50
observed_count = 5  # One illustrative site: 5 derived copies out of 100 sampled copies.
sampling = drifft.HypergeometricSampling(
    pop_size=history.final_pop_size,
    sample_size=sample_size,
    accuracy=1e-10,
)
# Marginalize over unknown population counts to obtain P(K=k) in the sample.
sample_probabilities = sampling.advance(population_probabilities)
# In practice, check sample mass and positivity before conditioning or taking logs.

# Condition only if the observation scheme selects sample-segregating sites.
segregating = sample_probabilities[1:-1]
conditional_probabilities = segregating / segregating.sum()
likelihood = sample_probabilities[observed_count]
# Removing the zero-count bin shifts interior indices down by one.
conditional_likelihood = conditional_probabilities[observed_count - 1]
print(f"P(K={observed_count}) = {likelihood:.6g}")
print(f"Log likelihood = {jnp.log(likelihood):.6g}")
print(f"P(K={observed_count} | sample segregating) = {conditional_likelihood:.6g}")

sample_copies = 2 * sample_size
counts = np.arange(1, sample_copies)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(counts / sample_copies, conditional_probabilities, label="Model")
ax.scatter(
    [observed_count / sample_copies],
    [conditional_likelihood],
    color="C1",
    zorder=3,
    label=f"K={observed_count} of n={sample_copies}",
)
ax.legend(frameon=False)
ax.set(
    xlabel="Sample derived-allele frequency",
    ylabel="Conditional count probability",
    yscale="log",
    title=f"Sample at {boundaries[-1]} generations ago",
)
fig.tight_layout()
fig.savefig("schiffels_durbin_likelihood.svg")
plt.show()
```

Recorded output:

```text
History endpoint: 252 generations ago
P(K=5) = 4.14902e-05
Log likelihood = -10.0901
P(K=5 | sample segregating) = 0.0375522
```

![Conditional sample allele-count probabilities, highlighting 5 derived copies out of 100.](../_static/examples/schiffels_durbin_likelihood.svg)

The observation of five derived copies is illustrative. The plot uses
sample-segregating ascertainment and requires an identified derived allele.
The full population distribution retains endpoint mass and permits re-entry
through recurrent mutation. This is a finite-allele likelihood, not an
infinite-sites spectrum with singleton mutation input or MSMC's likelihood for
inferring demography. Multisite composite-likelihood uncertainty requires
separate treatment of linkage and ascertainment.

## Differentiate the sample likelihood

Pass `geometry` and `sampling` explicitly to the outermost JIT. They contain
large precomputed arrays. Capturing them from the surrounding scope can embed
those arrays as constants in the compiled program and increase compilation time.
With `eqx.filter_jit`, their array leaves are runtime inputs, while settings
such as the integration method stay static. Passing the observed
count as an integer array also lets different counts reuse the compiled function.

Compute ancestral equilibrium inside the likelihood so it varies with the
fitted mutation and selection parameters.

```python
import equinox as eqx


def log_likelihood(log_parameters, geometry, method, sampling, observed_count):
    s, u, v = jnp.exp(log_parameters)
    # Preserve the mutation-then-selection order used in the forward calculation.
    process = drifft.Composition(
        drifft.Mutation(forward_rate=u, backward_rate=v),
        drifft.AdditiveSelection(s=s),
    )
    # Rebind the process while reusing demographic geometry and algorithm settings.
    transition = drifft.DemographicTransition(geometry, process, method=method)
    initial = transition.equilibrium_distribution(restart=400, rtol=1e-5, atol=1e-13)
    population = transition.advance(initial).distribution
    # Sampling sums over latent population counts; its fixed geometry is reusable.
    probabilities = sampling.advance(population)
    # A scalar count describes one site, so this is one log probability.
    return jnp.log(probabilities[observed_count])


@eqx.filter_jit
def directional_derivative(
    log_parameters, direction, geometry, method, sampling, observed_count
):
    # Differentiate only the fitted parameters. Geometry is already a JIT input.
    def objective(parameters):
        return log_likelihood(parameters, geometry, method, sampling, observed_count)

    return jax.jvp(objective, (log_parameters,), (direction,))


log_parameters = jnp.log(jnp.array([2e-4, 1e-8, 1e-8]))
count = jnp.asarray(observed_count)
gradient = jnp.stack([
    directional_derivative(log_parameters, direction, geometry, method, sampling, count)[1]
    for direction in jnp.eye(3)
])
```

The entries are derivatives of the unconditional single-site log likelihood with
respect to log selection strength, log forward rate, and log backward rate. For sample-segregating ascertainment, divide
by `probabilities[1:-1].sum()` before taking the log. Sampling sizes and geometry
remain fixed; gradients pass through the population probabilities. For an array
`observed_counts` of independent sites sharing this model and sample size, sum
the site contributions with `jnp.log(probabilities[observed_counts]).sum()`.
For dependent sites, that sum is a composite log likelihood.

## Numerical checks

Check the sample probabilities with finer Banded elements (smaller `resolution`)
and tighter binomial tails (smaller `tail_tol`) using the [accuracy guide](../guide/numerics.md). Tighten
sampling `accuracy` separately; its row-error budget does not bound relative
errors in rare sample bins or conditional likelihoods. See the
[sampling method](../methods/hypergeometric.md) for the approximation contract.

In the earlier run starting from an absent allele, sampling at `accuracy=1e-10` agreed with a SciPy
hypergeometric reference to a maximum relative difference of $4.2\times10^{-11}$
across both unconditional and sample-segregating probabilities. Both
log-likelihood differences were below $4.0\times10^{-11}$. Tightening sampling
to `1e-12` reduced the maximum relative difference below $1.2\times10^{-14}$.
These comparisons use the same evolved population distribution and validate
the sampling step, not demographic evolution or parameter gradients.

[Recorded comparisons and timings](../benchmarks.md#schiffelsdurbin-likelihood-calculation)
include an FFT comparison for this history.

## References

- Schiffels, S., and Durbin, R. (2014). *Inferring human population size and
  separation history from multiple genome sequences*. Nature Genetics **46**,
  919–925. [doi:10.1038/ng.3015](https://doi.org/10.1038/ng.3015).
- Spence, J. P., Zeng, J., Mostafavi, H., and Pritchard, J. K. (2023).
  *Scaling the discrete-time Wright–Fisher model to biobank-scale datasets*.
  Genetics **225**, iyad168. [doi:10.1093/genetics/iyad168](https://doi.org/10.1093/genetics/iyad168).
