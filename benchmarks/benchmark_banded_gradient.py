"""Benchmark a rational Krylov selection gradient through a full 14k-copy hold.

Warm times cover the compiled value-and-gradient call. Temporary bytes are
the compiler's estimate for that executable and exclude input/output buffers.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from compare_banded import initial_mass

import drifft


def main():
    """Compile and time the derivative of final mean allele frequency."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    copies = 14_000
    steps = 100
    strength = 0.05
    dimension = 192
    method = drifft.RationalKrylov(dimension=dimension, rtol=1e-10, atol=1e-13)

    def objective(strength, backend, mass, frequencies):
        """Expected final allele frequency under the selected transition."""
        result = method.advance(
            backend,
            mass,
            frequency_map=drifft.Underdominance(strength),
            generations=steps,
        )
        return result.distribution @ frequencies

    inputs = jax.block_until_ready(
        (
            jnp.asarray(strength),
            drifft.Banded(copies // 2),
            initial_mass(copies),
            jnp.arange(copies + 1) / copies,
        )
    )
    executable = jax.jit(jax.value_and_grad(objective)).lower(*inputs).compile()
    value, gradient = jax.block_until_ready(executable(*inputs))
    warm = []
    for _ in range(5):
        start = perf_counter()
        jax.block_until_ready(executable(*inputs))
        warm.append(perf_counter() - start)
    memory = executable.memory_analysis()
    report = dict(
        copies=copies,
        generations=steps,
        dimension=dimension,
        selection=strength,
        objective=float(value),
        gradient=float(gradient),
        temp_bytes=memory.temp_size_in_bytes if memory is not None else None,
        warm_seconds=warm,
        warm_median_seconds=float(np.median(warm)),
        device=str(jax.devices()[0]),
        jax=jax.__version__,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
