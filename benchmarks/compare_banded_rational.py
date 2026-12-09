"""Time band-LU RationalKrylov and Sequential on the same projected Banded holds."""

import argparse
import json
import platform
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from compare_banded import initial_mass, timed

import drifft


def advance(backend, mass, strength, method, steps):
    """Retain diagnostics even when an iteration misses the requested tolerance."""
    return method.advance(
        backend,
        mass,
        frequency_map=drifft.Underdominance(strength),
        generations=steps,
        throw=False,
    )


def main():
    """Compare warm full-count actions using default Banded geometry at 14k copies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    backend = drifft.Banded(7000)
    mass = initial_mass(14000)
    rows = []
    for steps in (100, 4545):
        for dimension in (None, 128, 192, 256):
            method = (
                drifft.Sequential()
                if dimension is None
                else drifft.RationalKrylov(dimension=dimension, rtol=1e-10, atol=1e-13)
            )
            result, timing = timed(
                advance, (backend, mass, jnp.asarray(0.05), method, steps), 3
            )
            if dimension is None:
                reference = np.asarray(result.distribution)
            rows.append(
                dict(
                    method=type(method).__name__,
                    dimension=dimension,
                    generations=steps,
                    converged=bool(result.converged),
                    error_estimate=float(result.error_estimate),
                    l1_to_sequential=float(
                        np.abs(np.asarray(result.distribution) - reference).sum()
                    ),
                    **timing,
                )
            )
    report = dict(
        copies=14000,
        reduced_dimension=backend.nodes.size,
        solver="pivoted band LU",
        forward_lower_bandwidth=backend.plan.upper_bandwidth,
        forward_upper_bandwidth=backend.plan.lower_bandwidth,
        selection=0.05,
        rtol=1e-10,
        atol=1e-13,
        platform=platform.platform(),
        device=str(jax.devices()[0]),
        jax=jax.__version__,
        results=rows,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
