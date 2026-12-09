"""Compare full-count Banded, hard assignment, Jacobi and FFT on two mixtures."""

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from compare_banded import evolve, initial_mass, note_mass, storage_bytes, timed

import drifft
from drifft._backend._hard_banded import HardBanded


def profile(backend, selection, repeats):
    """Measure projection, compact assembly, and matched dense/compact actions."""
    mass = initial_mass(backend._gene_copies)
    q = drifft.Transition(backend, drifft.Underdominance(selection)).probabilities
    phases = {}
    (weights, rows), phases["bind"] = timed(type(backend)._bind, (backend, q), repeats)
    reduced, phases["encode"] = timed(
        type(backend)._encode, (backend, weights, mass), repeats
    )
    _, phases["decode"] = timed(
        type(backend)._decode, (backend, rows, reduced), repeats
    )
    hybrid, phases["assemble"] = timed(
        type(backend)._assemble, (backend, weights, rows), repeats
    )
    out, phases["compact_forward"] = timed(
        type(hybrid).advance, (hybrid, reduced), repeats
    )
    _, phases["compact_transpose"] = timed(
        type(hybrid).expect, (hybrid, reduced), repeats
    )
    # Assemble the identical dense operator for this benchmark only.
    b = backend.corner_size
    n = reduced.size
    dense = np.zeros((n, n))
    dense[:b, :b] = hybrid.lower_corner
    dense[-b:, -b:] = hybrid.upper_corner
    band = np.asarray(hybrid.core.coefficients)
    columns = b + np.asarray(hybrid.core.starts)[:, None] + np.arange(band.shape[1])
    dense[np.arange(b, n - b)[:, None], columns] = band
    for block, data in zip(hybrid.blocks, hybrid.interfaces, strict=True):
        dense[
            block.row : block.row + block.height, block.col : block.col + block.width
        ] = data
    check, phases["dense_forward"] = timed(
        jnp.matmul, (reduced, jnp.asarray(dense)), repeats
    )
    return dict(
        selection=selection,
        dimension=n,
        core_band_shape=list(band.shape),
        band_bytes=band.nbytes,
        interface_bytes=sum(x.nbytes for x in hybrid.interfaces),
        operator_bytes=storage_bytes(hybrid),
        dense_bytes=dense.nbytes,
        dense_forward_l1=float(np.abs(out - check).sum()),
        row_bytes=rows.nbytes,
        encoder_bytes=storage_bytes(weights),
        lebesgue_factor=float(jnp.max(jnp.sum(abs(weights[1]), axis=1)))
        if weights
        else 1.0,
        phases=phases,
    )


def main():
    """Run matched count-space comparisons and save every timing sample."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copies", type=int, default=64000)
    parser.add_argument("--generations", type=int, nargs="+", default=[1, 100])
    parser.add_argument("--selections", type=float, nargs="+", default=[0.0, 0.05])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.generations) < 0:
        parser.error("repeats must be positive and generations nonnegative")
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)
    m = args.copies
    fixture = note_mass(m)
    results = []
    profiles = []
    report = dict(
        device=str(jax.devices()[0]),
        platform=platform.platform(),
        jax=jax.__version__,
        copies=m,
        results=results,
        profiles=profiles,
        command=sys.argv[1:],
        dtype="float64",
    )
    for sel in args.selections:
        references = {}
        for name, constructor in (
            ("FFT", drifft.FFT),
            ("Jacobi", drifft.Jacobi),
            (
                "HardBanded",
                lambda n, sel=sel: HardBanded(n, max_shift_sd=4 if sel else 2),
            ),
            ("Banded", drifft.Banded),
        ):
            start = time.perf_counter()
            backend = jax.block_until_ready(constructor(m // 2))
            geometry = time.perf_counter() - start
            for t in args.generations:
                # Time each full-count distribution separately.
                for mixture, x in (("original", initial_mass(m)), ("note", fixture)):
                    result, timing = timed(
                        evolve, (backend, x, jnp.asarray(sel), t), args.repeats
                    )
                    output = np.asarray(result)
                    if name == "FFT":
                        references[t, mixture] = output
                    row = dict(
                        backend=name,
                        selection=sel,
                        generations=t,
                        mixture=mixture,
                        geometry_seconds=geometry,
                        geometry_bytes=storage_bytes(backend),
                        l1_to_fft=float(np.abs(output - references[t, mixture]).sum()),
                        mass_defect=float(output.sum() - 1),
                        negative_mass=float(-output[output < 0].sum()),
                        **timing,
                    )
                    print(
                        name,
                        sel,
                        t,
                        mixture,
                        row["l1_to_fft"],
                        row["warm_median_seconds"],
                        flush=True,
                    )
                    results.append(row)
            if isinstance(backend, drifft.Banded):
                profiles.append(profile(backend, sel, args.repeats))
            jax.clear_caches()
    # ru_maxrss is in bytes on macOS, KiB on Linux. Includes every backend.
    report["process_peak_rss_bytes"] = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
