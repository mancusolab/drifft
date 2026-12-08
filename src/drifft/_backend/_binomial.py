"""Binomial sampling weights shared by FFT boundary rows and Banded group rows."""

import math
from typing import cast

import jax
import jax.core
import jax.numpy as jnp
from jax.experimental import hijax
from jax.scipy.special import xlog1py, xlogy

from .._batching import BatchablePrimitive


class _BinomialWeights(BatchablePrimitive):
    r"""Evaluate binomial weights with endpoint-safe probability derivatives.

    For integer count $j$ and fixed degree $n$, the mathematical weight is
    $B_{n,j}(q)=\binom nj q^j(1-q)^{n-j}$. The primal uses log weights in the
    interior and exact endpoint values. Its probability derivative uses
    $B'_{n,j}=n(B_{n-1,j-1}-B_{n-1,j})$, with out-of-range counts contributing
    zero, rather than differentiating logarithms at $q=0$ or $q=1$.

    Counts are integer indices and the degree is static. The auxiliary log-weight
    input carries multiplicative weight tangents on interior rows. Endpoint
    values are independent of this input. Probability
    rules recursively reuse lower-degree primitives, retaining finite polynomial
    endpoint derivatives under nested AD. The operation is nonlinear, so reverse
    mode transposes its JVP's linearization, not the weight evaluation itself.
    """

    def __init__(self, counts, logchoose, probabilities, *, size):
        """Declare the row-by-count output and static binomial degree."""
        self.in_avals = (counts, logchoose, probabilities)
        self.out_aval = jax.core.ShapedArray(
            (probabilities.shape[0], counts.shape[0]), probabilities.dtype
        )
        self.params = dict(size=size)
        super().__init__()

    def expand(self, *args):
        """Evaluate weights with exact endpoint values and zero out-of-range indices."""
        counts, logchoose, probabilities = args
        size = cast(int, self.params["size"])
        endpoint = (probabilities == 0) | (probabilities == 1)
        safe = jnp.where(endpoint, 0.5, probabilities)[:, None]
        weights = jnp.exp(
            logchoose + xlogy(counts, safe) + xlog1py(size - counts, -safe)
        )
        weights = jnp.where(
            probabilities[:, None] == 0,
            counts == 0,
            jnp.where(probabilities[:, None] == 1, counts == size, weights),
        )
        return jnp.where((counts >= 0) & (counts <= size), weights, 0.0)

    def jvp(self, primals, tangents):
        """Apply the lower-degree binomial identity, including at endpoints."""
        counts, logchoose, probabilities = primals
        _, dlogchoose, dprobabilities = tangents
        size = cast(int, self.params["size"])
        weights = self(counts, logchoose, probabilities)
        tangent = (
            hijax.Zero(self.out_aval.to_tangent_aval())
            if isinstance(dlogchoose, hijax.Zero)
            else jnp.where(
                ((probabilities == 0) | (probabilities == 1))[:, None],
                0.0,
                weights * dlogchoose,
            )
        )
        if isinstance(dprobabilities, hijax.Zero) or size == 0:
            return weights, tangent
        # d B[n,j]/dp = n*(B[n-1,j-1] - B[n-1,j]). Reusing this
        # rule recursively also gives finite, matched higher derivatives.
        # size is static, so math.log supplies a trace-time constant.
        # Integer count windows may use int32 indices. Convert before log so
        # the derivative weights retain the precision of the primal weights.
        degree_counts = counts.astype(logchoose.dtype)
        left_logchoose = (
            logchoose + jnp.log(jnp.maximum(degree_counts, 1)) - math.log(size)
        )
        right_logchoose = (
            logchoose + jnp.log(jnp.maximum(size - degree_counts, 1)) - math.log(size)
        )
        derivative = size * (
            _binomial_weights(size - 1, counts - 1, left_logchoose, probabilities)
            - _binomial_weights(size - 1, counts, right_logchoose, probabilities)
        )
        contribution = derivative * dprobabilities[:, None]
        tangent = (
            contribution if isinstance(tangent, hijax.Zero) else tangent + contribution
        )
        return weights, tangent

    lin, linearized = hijax.linearize_from_jvp
    vjp_fwd, vjp_bwd_retval = hijax.vjp_from_jvp

    def batch_dim_rule(self, axis_data, dims):
        """Keep tangent-only batching from marking the primal output as mapped."""
        return 0 if any(dim is not None for dim in dims) else None


def _binomial_weights(size, counts, logchoose, probabilities):
    """Bind endpoint-safe weights with rules preserved through nested transforms."""
    return _BinomialWeights(
        jax.typeof(counts),
        jax.typeof(logchoose),
        jax.typeof(probabilities),
        size=size,
    )(counts, logchoose, probabilities)
