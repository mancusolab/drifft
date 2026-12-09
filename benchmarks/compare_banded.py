"""Measure compact and dense storage of identical grouped Wright–Fisher rows."""

# pattern: Imperative Shell
import argparse
import importlib.metadata
import json
import platform
import sys
import time
from functools import partial
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import binom

import drifft
from drifft._backend._hard_banded import HardBanded
from drifft._backend._hybrid import plan_hybrid


def timed(function, args, repeats):
    """Compile with dynamic array arguments, then time synchronized warm calls."""
    jax.block_until_ready(args)
    start = time.perf_counter()
    arrays, static = eqx.partition(args, eqx.is_array)
    executable = (
        jax.jit(lambda a: function(*eqx.combine(a, static))).lower(arrays).compile()
    )
    compiled = time.perf_counter() - start
    result = jax.block_until_ready(executable(arrays))
    warm = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = jax.block_until_ready(executable(arrays))
        warm.append(time.perf_counter() - start)
    return result, {
        "compile_seconds": compiled,
        "warm_median_seconds": float(np.median(warm)),
        "warm_seconds": warm,
    }


def storage_bytes(tree):
    """Count unique persistent array buffers, including integer geometry."""
    buffers = {
        x.unsafe_buffer_pointer(): x.nbytes
        for x in jax.tree.leaves(tree)
        if isinstance(x, jax.Array) and x.size
    }
    return sum(buffers.values())


def dense_condensed(begin, membership, rows):
    """Sum the same retained count probabilities into a dense condensed matrix."""
    counts = begin[:, None] + jnp.arange(rows.shape[1])
    column = membership[jnp.minimum(counts, membership.size - 1)]
    row = jnp.arange(rows.shape[0])[:, None]
    return (
        jnp.zeros((rows.shape[0], rows.shape[0]), rows.dtype).at[row, column].add(rows)
    )


def note_mass(copies):
    """Four equally weighted starts used in the projection experiment."""
    if copies < 108 or copies % 2:
        raise ValueError(
            "the four-point fixture requires an even count of at least 108"
        )
    sites = [37, round(copies * 0.1645), round(copies * 0.5002), copies - 107]
    return jnp.zeros(copies + 1).at[jnp.array(sites)].add(0.25)


def initial_mass(size):
    """Mix rare and common delta starts with a broad uniform component."""
    mass = jnp.full(size + 1, 0.2 / (size + 1))
    return mass.at[1].add(0.4).at[size // 3].add(0.4)


def representation(size, settings, generations, selection, repeats):
    """Compare mass actions, including projection, assembly and reconstruction."""
    start = time.perf_counter()
    backend = HardBanded(size // 2, **settings)
    jax.block_until_ready(backend)
    geometry_seconds = time.perf_counter() - start
    mass = initial_mass(size)
    probabilities = drifft.Underdominance(selection)(jnp.arange(size + 1) / size)
    times = {}
    rows, times["sample_rows"] = timed(
        type(backend)._sample_rows, (backend, probabilities), repeats
    )
    plan = backend.hybrid_plan
    hybrid, times["assemble_hybrid"] = timed(type(plan).assemble, (plan, rows), repeats)
    # Preserve singleton boundary groups, but store every row in a single band.
    start = time.perf_counter()
    pure_plan = plan_hybrid(
        np.asarray(backend.membership),
        np.asarray(backend.begin),
        np.asarray(backend.end),
        0,
    )
    jax.block_until_ready(pure_plan)
    pure_planning = time.perf_counter() - start
    pure, times["assemble_pure_band"] = timed(
        type(pure_plan).assemble, (pure_plan, rows), repeats
    )
    dense, times["assemble_dense"] = timed(
        dense_condensed, (backend.begin, backend.membership, rows), repeats
    )
    reduced, times["encode"] = timed(type(backend)._encode, (backend, mass), repeats)
    _, times["decode"] = timed(type(backend)._decode, (backend, rows, reduced), repeats)
    errors = {}
    pure_errors = {}
    for steps in dict.fromkeys([1, generations]):

        def hybrid_action(operator, vector, steps=steps):
            return jax.lax.fori_loop(0, steps, lambda _, v: operator.advance(v), vector)

        def dense_action(operator, vector, steps=steps):
            return jax.lax.fori_loop(0, steps, lambda _, v: operator.T @ v, vector)

        actual, times[f"hybrid_{steps}"] = timed(
            hybrid_action, (hybrid, reduced), repeats
        )
        expected, times[f"dense_{steps}"] = timed(
            dense_action, (dense, reduced), repeats
        )
        plain, times[f"pure_band_{steps}"] = timed(
            hybrid_action, (pure, reduced), repeats
        )
        errors[steps] = float(jnp.sum(jnp.abs(expected - actual)))
        pure_errors[steps] = float(jnp.sum(jnp.abs(expected - plain)))
    return {
        "gene_copies": size,
        "geometry": settings,
        "groups": int(reduced.size),
        "generations": generations,
        "pure_band_plan_seconds": pure_planning,
        "pure_band_bytes": storage_bytes(pure),
        "pure_band_shape": list(pure.core.coefficients.shape),
        "pure_band_l1_difference": pure_errors,
        "geometry_seconds": geometry_seconds,
        "geometry_bytes": storage_bytes(backend),
        "padded_row_shape": list(rows.shape),
        "row_bytes": rows.nbytes,
        "dense_bytes": dense.nbytes,
        "hybrid_bytes": storage_bytes(hybrid),
        "hybrid_coefficients": sum(
            x.size
            for x in jax.tree.leaves(hybrid)
            if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating)
        ),
        "core_band_shape": list(hybrid.core.coefficients.shape),
        "corner_shapes": [
            list(hybrid.lower_corner.shape),
            list(hybrid.upper_corner.shape),
        ],
        "interface_shapes": [list(block.shape) for block in hybrid.interfaces],
        "interface_bytes": sum(block.nbytes for block in hybrid.interfaces),
        "timings": times,
        "mass_action_l1_difference": errors,
    }


def evolve(backend, state, selection, generations):
    """Use the public Sequential epoch interface, including parameter assembly."""
    return (
        drifft.Sequential()
        .advance(
            backend,
            state,
            frequency_map=drifft.Underdominance(selection),
            generations=generations,
        )
        .distribution
    )


def compare(size, settings, generations, selection, repeats, target, refine):
    """Check accuracy on the same input and interval alongside end-to-end cost."""
    mass = initial_mass(size)
    outputs = {}
    results = {}
    constructors = {
        "FFT": lambda: drifft.FFT(size // 2),
        "Jacobi": lambda: drifft.Jacobi(size // 2),
        "Banded": partial(HardBanded, size // 2, **settings),
    }
    if size > 2 * settings["corner_size"]:
        for resolution in refine:
            constructors[f"Banded (eta={resolution})"] = partial(
                HardBanded, size // 2, **(settings | {"resolution": resolution})
            )
    for name, constructor in constructors.items():
        start = time.perf_counter()
        backend = jax.block_until_ready(constructor())
        prepare = time.perf_counter() - start
        output, timing = timed(
            evolve, (backend, mass, jnp.asarray(selection), generations), repeats
        )
        outputs[name] = np.asarray(output)
        results[name] = {
            "geometry_seconds": prepare,
            "geometry_bytes": storage_bytes(backend),
            **timing,
        }
    if size <= 512:
        q = np.asarray(drifft.Underdominance(selection)(jnp.arange(size + 1) / size))
        matrix = binom.pmf(np.arange(size + 1), size, q[:, None])
        reference = np.asarray(mass) @ np.linalg.matrix_power(matrix, generations)
        reference_name = "full SciPy binomial power"
    else:
        reference = outputs["FFT"]
        reference_name = "FFT (Jacobi cross-check)"
    for name, output in outputs.items():
        error = float(np.abs(output - reference).sum())
        results[name].update(l1_error=error, meets_error_target=error <= target)
    return {
        "gene_copies": size,
        "generations": generations,
        "geometry": settings,
        "reference": reference_name,
        "results": results,
    }


def sweep(size, settings, generations, selection):
    """Compare grouping error, truncation and evolved summaries to full binomials."""
    grid = np.arange(size + 1)
    q = np.asarray(drifft.Underdominance(selection)(jnp.asarray(grid) / size))
    matrix = binom.pmf(grid, size, q[:, None])
    reward = np.sin(0.379 * grid)
    starts = np.stack(
        (
            np.eye(1, size + 1, 1)[0],
            np.eye(1, size + 1, size // 3)[0],
            np.full(size + 1, 1 / (size + 1)),
        )
    )
    exact = {t: starts @ np.linalg.matrix_power(matrix, t) for t in generations}
    reports = []
    for config in settings:
        backend = HardBanded(size // 2, **config)
        ids = np.asarray(backend.membership)
        reps = np.asarray(backend.representatives)
        lost = binom.cdf(np.asarray(backend.begin) - 1, size, q[reps]) + binom.sf(
            np.asarray(backend.end), size, q[reps]
        )
        transition = drifft.Transition(backend, drifft.Underdominance(selection))
        report = {
            "geometry": config,
            "groups": int(reps.size),
            "max_grouping_row_l1": float(
                np.abs(matrix[reps[ids]] - matrix).sum(axis=1).max()
            ),
            "max_discarded_binomial_mass": float(lost.max()),
            "max_signed_expect_error": float(
                np.max(np.abs(np.asarray(transition.expect(reward)) - matrix @ reward))
            ),
            "intervals": [],
        }
        for t in generations:
            result = np.asarray(
                jax.vmap(
                    lambda x, t=t, backend=backend: evolve(backend, x, selection, t)
                )(jnp.asarray(starts))
            )
            delta = result - exact[t]
            freq = grid / size
            report["intervals"].append(
                {
                    "generations": t,
                    "l1_error_per_start": np.abs(delta).sum(axis=1).tolist(),
                    "max_mass_defect": float(np.abs(result.sum(axis=1) - 1).max()),
                    "minimum_mass": float(result.min()),
                    "max_endpoint_error": float(np.abs(delta[:, [0, -1]]).max()),
                    "max_mean_frequency_error": float(np.abs(delta @ freq).max()),
                    "max_heterozygosity_error": float(
                        np.abs(delta @ (2 * freq * (1 - freq))).max()
                    ),
                }
            )
        reports.append(report)
    return reports


def main():
    """Write synchronized timings and measured accuracy for one experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("storage", "compare", "sweep"))
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--generations", type=int, nargs="+")
    parser.add_argument(
        "--corner",
        type=int,
        help="singleton counts per end (default 128, capped at size/8 for the default sweep)",
    )
    parser.add_argument("--resolution", type=float, default=0.5)
    parser.add_argument(
        "--refine",
        type=float,
        nargs="*",
        default=[],
        help="additional Banded resolutions for end-to-end comparisons",
    )
    parser.add_argument("--max-shift-sd", type=float, default=2.0)
    parser.add_argument("--tail", type=float, default=1e-10)
    parser.add_argument("--selection", type=float, default=0.0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--error-target", type=float, default=0.01)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    defaults = {"storage": [6000, 16000, 64000], "compare": [256, 6000], "sweep": [256]}
    sizes = args.sizes or defaults[args.mode]
    durations = args.generations or (
        [1, 10, 100, 1000, 5000, 10000] if args.mode == "sweep" else [100]
    )
    if any(m % 2 or m < 2 for m in sizes) or min(durations) < 1 or args.repeats < 1:
        parser.error(
            "sizes must be positive even gene-copy counts, generations and repeats positive"
        )
    if args.corner is not None and args.corner < 1:
        parser.error("--corner must be positive")
    if any(not np.isfinite(r) or r <= 0 for r in [args.resolution, *args.refine]):
        parser.error("resolutions must be finite and positive")
    if not 0 < args.tail < 1:
        parser.error("--tail must be between zero and one")
    if not 0 <= args.selection <= 1:
        parser.error("--selection must be a finite heterozygote disadvantage in [0, 1]")
    if not np.isfinite(args.error_target) or args.error_target < 0:
        parser.error("--error-target must be finite and nonnegative")
    if args.mode == "sweep" and max(sizes) > 512:
        parser.error("dense accuracy sweeps are limited to 512 gene copies")
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    jnp.zeros(()).block_until_ready()
    report = {
        "command": sys.argv[1:],
        "device": str(jax.devices()[0]),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "dtype": "float64",
        "versions": {
            p: importlib.metadata.version(p)
            for p in ("jax", "jaxlib", "equinox", "lineax", "numpy", "scipy")
        },
        "selection": args.selection,
        "l1_error_target": args.error_target,
        "runs": [],
    }
    for size in sizes:
        corner = args.corner
        if corner is None:
            corner = min(128, max(1, size // 8)) if args.mode == "sweep" else 128
        settings = dict(
            corner_size=min(corner, size // 2),
            resolution=args.resolution,
            tail_tol=args.tail,
            max_shift_sd=args.max_shift_sd,
        )
        if args.mode == "sweep":
            configs = [
                settings,
                settings | {"corner_size": min(size // 2, 2 * settings["corner_size"])},
                settings | {"resolution": settings["resolution"] / 2},
                settings | {"tail_tol": settings["tail_tol"] / 1000},
                settings | {"resolution": float(1 / np.sqrt(size))},
            ]
            report["runs"].append(
                {
                    "gene_copies": size,
                    "configurations": sweep(size, configs, durations, args.selection),
                }
            )
        else:
            for t in durations:
                if args.mode == "storage":
                    row = representation(
                        size, settings, t, args.selection, args.repeats
                    )
                else:
                    row = compare(
                        size,
                        settings,
                        t,
                        args.selection,
                        args.repeats,
                        args.error_target,
                        args.refine,
                    )
                report["runs"].append(row)
        jax.clear_caches()
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
