"""Validate full-count projected evolution against a windowed SciPy binomial chain."""

import argparse
import json
import platform
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from compare_banded import evolve, initial_mass, note_mass
from scipy.sparse import csr_matrix
from scipy.stats import binom

import drifft


def forward_matrix(m, q):
    """Build the transpose with count-contiguous rows, bounding peak scratch."""
    sigma = np.sqrt(m * q * (1 - q))
    begin = np.maximum(0, np.floor(m * q - 10 * sigma - 40)).astype(int)
    end = np.minimum(m, np.ceil(m * q + 10 * sigma + 40)).astype(int)
    dest = np.arange(m + 1)
    first = np.searchsorted(np.maximum.accumulate(end), dest)
    stop = np.searchsorted(np.minimum.accumulate(begin[::-1])[::-1], dest, side="right")
    indptr = np.r_[0, np.cumsum(stop - first, dtype=np.int64)]
    indices = np.empty(indptr[-1], np.int32)
    values = np.empty(indptr[-1], np.float64)
    for start in range(0, m + 1, 256):
        finish = min(m + 1, start + 256)
        sl = slice(indptr[start], indptr[finish])
        k = np.repeat(dest[start:finish], stop[start:finish] - first[start:finish])
        src = first[k] + np.arange(sl.start, sl.stop) - indptr[k]
        indices[sl] = src
        values[sl] = np.where(
            (k >= begin[src]) & (k <= end[src]), binom.pmf(k, m, q[src]), 0
        )
    omitted = binom.cdf(begin - 1, m, q) + binom.sf(end, m, q)
    return csr_matrix((values, indices, indptr), shape=(m + 1, m + 1)), float(
        max(omitted)
    )


def main():
    """Measure one-step row errors and full-count propagation without timing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copies", type=int, default=64000)
    parser.add_argument("--generations", type=int, nargs="+", default=[1, 2, 10, 100])
    parser.add_argument("--resolution", type=float, default=8)
    parser.add_argument("--nodes", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.generations) < 0:
        parser.error("generations must be nonnegative")
    jax.config.update("jax_enable_x64", True)
    m = args.copies
    grid = np.arange(m + 1) / m
    backend = drifft.Banded(
        m // 2, resolution=args.resolution, nodes_per_element=args.nodes
    )
    seeds = np.stack([initial_mass(m), note_mass(m)], axis=1)
    cases = []
    for s in [0.0, 0.05]:
        q = grid * (1 - s * (1 - grid)) / (1 - 2 * s * grid * (1 - grid))
        matrix, omitted = forward_matrix(m, q)
        samples = np.unique(
            np.r_[
                0,
                1,
                backend.corner_size + np.arange(-1, 2),
                m - backend.corner_size + np.arange(-1, 2),
                m - 1,
                m,
                np.linspace(1, m - 1, 65).astype(int),
            ]
        )
        transition = drifft.Transition(backend, drifft.Underdominance(s))

        @jax.jit
        def row(i, transition=transition):
            return transition.advance(jnp.zeros(m + 1).at[i].set(1))

        errors = [
            float(abs(np.asarray(row(i)) - binom.pmf(np.arange(m + 1), m, q[i])).sum())
            for i in samples
        ]
        measurements = []
        exact = seeds
        for t in range(max(args.generations) + 1):
            if t:
                exact = matrix @ exact
            if t not in args.generations:
                continue
            actual = np.stack(
                [
                    np.asarray(evolve(backend, jnp.asarray(seed), s, t))
                    for seed in seeds.T
                ],
                axis=1,
            )
            delta = actual - exact
            measurements.append(
                dict(
                    generations=t,
                    l1=abs(delta).sum(axis=0).tolist(),
                    max_endpoint_error=abs(delta[[0, -1]]).max(axis=0).tolist(),
                    mean_error=(grid @ delta).tolist(),
                    heterozygosity_error=((2 * grid * (1 - grid)) @ delta).tolist(),
                    mass_defect=(actual.sum(axis=0) - 1).tolist(),
                    negative_mass=(-np.minimum(actual, 0).sum(axis=0)).tolist(),
                )
            )
        cases.append(
            dict(
                selection=s,
                max_reference_tail=omitted,
                reference_entries=int(matrix.nnz),
                sampled_counts=samples.tolist(),
                sampled_row_max_l1=max(errors),
                sampled_row_median_l1=float(np.median(errors)),
                measurements=measurements,
            )
        )
        del matrix
    report = dict(
        platform=platform.platform(),
        copies=m,
        resolution=args.resolution,
        nodes=args.nodes,
        mixtures=["original", "note"],
        cases=cases,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
