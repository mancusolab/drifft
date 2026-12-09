"""Time prepared JAX corrected Toeplitz and stored-band Wright–Fisher powers."""

import argparse
import json
import platform
import time
from decimal import Decimal, localcontext
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from compare_banded import initial_mass, storage_bytes, timed
from scipy.stats import binom

import drifft


def _power(operator, mass, steps):
    return jax.lax.fori_loop(0, steps, lambda _, state: operator.mv(state), mass)


@eqx.filter_jit
def _sample_rows(operator, starts):
    return jax.vmap(operator.mv)(starts)


def _binomial_group_references(copies, cuts, q):
    """Compare CDF differences with an independently normalized mode-centered PMF."""
    upper = np.r_[cuts[1:], copies + 1] - 1
    lower = cuts - 1
    below = binom.cdf(upper, copies, q) - binom.cdf(lower, copies, q)
    above = binom.sf(lower, copies, q) - binom.sf(upper, copies, q)
    cdf = np.where(lower > copies * q, above, below)
    weights = np.zeros(copies + 1)
    mode = min(copies, int((copies + 1) * q))
    weights[mode] = 1
    if 0 < q < 1:
        # Both recurrences march outwards with ratios <= 1, so underflow
        # is confined to negligible tails. Every count participates.
        left = np.arange(mode, 0, -1, dtype=float)
        right = np.arange(mode, copies, dtype=float)
        weights[:mode] = np.cumprod((left / (copies - left + 1)) * ((1 - q) / q))[::-1]
        weights[mode + 1 :] = np.cumprod(
            ((copies - right) / (right + 1)) * (q / (1 - q))
        )
    pmf = np.add.reduceat(weights, cuts)
    return cdf, pmf / pmf.sum()


def _decimal_group_row(copies, membership, q):
    """Compute a 60-digit PMF recurrence at the worst CDF-reference row."""
    with localcontext() as ctx:
        ctx.prec = 60
        probability = Decimal.from_float(float(q))
        mode = min(copies, int((copies + 1) * probability))
        totals = [Decimal(0) for _ in range(int(membership[-1]) + 1)]
        totals[membership[mode]] = Decimal(1)
        if 0 < probability < 1:
            odds = probability / (1 - probability)
            weight = Decimal(1)
            for k in range(mode, 0, -1):
                weight *= Decimal(k) / ((copies - k + 1) * odds)
                totals[membership[k - 1]] += weight
                if weight < Decimal("1e-50"):
                    break
            weight = Decimal(1)
            for k in range(mode, copies):
                weight *= (copies - k) * odds / (k + 1)
                totals[membership[k + 1]] += weight
                if weight < Decimal("1e-50"):
                    break
        total = sum(totals, start=Decimal(0))
        return np.array([float(x / total) for x in totals])


def _row_errors(operator, sample, cdf, pmf, copies, geometry, probabilities):
    """Apply basis rows in chunks and measure disagreement against both references."""
    corner = geometry.corner_size
    reps = np.asarray(geometry.representatives)
    observed = []
    for start in range(0, len(sample), 8):
        seeds = jax.nn.one_hot(
            jnp.asarray(sample[start : start + 8]), len(reps), dtype=jnp.float64
        )
        observed.append(np.asarray(_sample_rows(operator, seeds)))
    rows = np.concatenate(observed)
    cdf_error = np.abs(rows - cdf)
    pmf_error = np.abs(rows - pmf)
    core = slice(corner, -corner)
    core_cdf = cdf_error[:, core].sum(axis=1)
    core_pmf = pmf_error[:, core].sum(axis=1)
    worst = core_cdf.argmax()
    source = reps[sample[worst]]
    checked = _decimal_group_row(
        copies, np.asarray(geometry.membership), probabilities[source]
    )
    return dict(
        max_row_l1=float(pmf_error.sum(axis=1).max()),
        max_core_row_l1=float(core_pmf.max()),
        min_coefficient=float(rows.min()),
        worst_core_pmf_source=int(reps[sample[core_pmf.argmax()]]),
        max_core_cdf_l1=float(core_cdf[worst]),
        worst_core_cdf_source=int(source),
        decimal_core_l1_at_worst_cdf_source=float(
            np.abs(checked[core] - rows[worst, core]).sum()
        ),
    )


def benchmark(
    copies,
    corner,
    resolution,
    orders,
    repeats,
    steps,
    selection,
    max_shift_sd,
    all_rows,
):
    """Compare identical grouping and full hybrid actions against binomial group sums."""
    settings = dict(
        corner_size=corner, resolution=resolution, max_shift_sd=max_shift_sd
    )
    method = drifft.Sequential()
    mapping = drifft.Underdominance(selection)
    grid = jnp.arange(copies + 1) / copies
    probabilities = np.asarray(mapping.apply(grid))
    initial = initial_mass(copies)
    ref_geometry = drifft.Banded(copies // 2, **settings)
    groups = np.asarray(ref_geometry.membership)
    cuts = np.r_[0, np.flatnonzero(np.diff(groups)) + 1]
    reps = np.asarray(ref_geometry.representatives)
    effective_corner = ref_geometry.corner_size
    # Include both outermost core rows and points across its center.
    sample = np.unique(
        np.linspace(effective_corner, len(reps) - effective_corner - 1, 9)
        .round()
        .astype(int)
    )
    if all_rows:
        sample = np.arange(effective_corner, len(reps) - effective_corner)
    references = [
        _binomial_group_references(copies, cuts, probabilities[reps[i]]) for i in sample
    ]
    cdf, pmf = np.asarray(references).transpose(1, 0, 2)
    baselines = {}
    results = []
    for order in (None, *orders):
        start = time.perf_counter()
        backend = (
            drifft.Banded(copies // 2, **settings)
            if order is None
            else drifft.CorrectedToeplitz(copies // 2, **settings, order=order)
        )
        jax.block_until_ready(backend)
        geometry_time = time.perf_counter() - start
        prepare = eqx.filter_jit(
            lambda b, m: drifft.prepare_epoch(
                method, b, frequency_map=m, generations=steps + 1
            )
        )
        start = time.perf_counter()
        problem = jax.block_until_ready(prepare(backend, mapping))
        first_prepare = time.perf_counter() - start
        start = time.perf_counter()
        problem = jax.block_until_ready(prepare(backend, mapping))
        warm_prepare = time.perf_counter() - start
        seed = problem.encode(initial)
        accuracy = _row_errors(
            problem.operator, sample, cdf, pmf, copies, ref_geometry, probabilities
        )
        times = {}
        errors = {}
        for duration in dict.fromkeys([1, steps]):
            result, times[duration] = timed(
                _power, (problem.operator, seed, duration), repeats
            )
            if order is None:
                baselines[duration] = np.asarray(result)
            errors[duration] = float(
                np.abs(np.asarray(result) - baselines[duration]).sum()
            )
        results.append(
            {
                "backend": type(backend).__name__,
                "order": order,
                "gene_copies": copies,
                "groups": len(reps),
                "geometry_seconds": geometry_time,
                "first_prepare_seconds": first_prepare,
                "warm_prepare_seconds": warm_prepare,
                "operator_array_bytes": storage_bytes(problem.operator),
                "core_rows_checked": len(sample),
                **accuracy,
                "warm_forward_actions": times,
                "mixture_l1_vs_banded": errors,
            }
        )
    return results


def main():
    """Run a synchronized CPU comparison and emit machine-readable observations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copies", type=int, nargs="+", default=[6000, 64000])
    parser.add_argument("--orders", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--corner", type=int, default=128)
    parser.add_argument("--resolution", type=float, default=0.5)
    parser.add_argument("--selection", type=float, default=0.0)
    parser.add_argument("--max-shift-sd", type=float, default=2.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument(
        "--all-rows", action="store_true", help="check every core row against SciPy"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if any(n < 2 or n % 2 for n in args.copies) or min(args.steps, args.repeats) < 1:
        parser.error(
            "gene-copy counts must be positive and even, steps and repeats positive"
        )
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_enable_compilation_cache", False)
    runs = []
    for copies in args.copies:
        runs.extend(
            benchmark(
                copies,
                args.corner,
                args.resolution,
                args.orders,
                args.repeats,
                args.steps,
                args.selection,
                args.max_shift_sd,
                args.all_rows,
            )
        )
        jax.clear_caches()
    report = dict(
        jax=jax.__version__,
        platform=platform.platform(),
        device=str(jax.devices()[0]),
        precision="float64",
        corner_size=args.corner,
        resolution=args.resolution,
        selection=args.selection,
        max_shift_sd=args.max_shift_sd,
        all_rows=args.all_rows,
        repeats=args.repeats,
        steps=args.steps,
        runs=runs,
    )
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
