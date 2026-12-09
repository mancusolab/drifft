"""Compare warm Banded holds on identical incoming states from the SD history."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import drifft


def timed(function, *args, **kwargs):
    """Measure one synchronized invocation, including dispatch."""
    start = perf_counter()
    result = jax.block_until_ready(function(*args, **kwargs))
    return result, perf_counter() - start


class _SDHoldMethod(drifft.AbstractEpochMethod):
    """Benchmark a duration cutoff on this fixed forward history."""

    rational: drifft.RationalKrylov
    rational_from: int = eqx.field(static=True)

    def validate(self, backend, frequency_map):
        """Validate the rational method on the scheduled backend."""
        self.rational.validate(backend, frequency_map)

    def solve(self, problem, initial):
        """The benchmark selects its method before epoch preparation."""
        raise NotImplementedError("Use advance for duration-based selection")

    def advance(self, backend, distribution, *, generations, **kwargs):
        """Delegate the entire hold, including preparation, to its chosen method."""
        method = (
            self.rational if generations >= self.rational_from else drifft.Sequential()
        )
        return method.advance(backend, distribution, generations=generations, **kwargs)


def end_to_end(geometry, frequency, rational, cutoff, geometry_seconds, start):
    """Time both complete runs, repeating equilibrium and sampling each time."""
    if cutoff <= 0:
        method = rational
    elif cutoff > max(geometry.demography.generations) - 1:
        method = drifft.Sequential()
    else:
        method = _SDHoldMethod(rational, cutoff)
    model = drifft.DemographicTransition(geometry, frequency, method=method)
    times = {"geometry": geometry_seconds}
    sampling = None

    def sample(sampling, population):
        law = sampling.advance(population)
        return jnp.stack((law[5], jnp.log(law[5]), law[5] / law[1:-1].sum(), law.sum()))

    for label in ("first", "warm"):
        if label == "warm":
            start = perf_counter()
        initial, times[f"{label}_equilibrium"] = timed(
            model.equilibrium_distribution, restart=400, rtol=1e-5, atol=1e-13
        )
        result, times[f"{label}_propagation"] = timed(model.advance, initial)
        if not bool(result.converged):
            raise RuntimeError("Full history failed to converge")
        if sampling is None:
            sampling, times["sampling_geometry"] = timed(
                drifft.HypergeometricSampling,
                pop_size=model.demography.final_pop_size,
                sample_size=50,
                accuracy=1e-10,
            )

        sampled, times[f"{label}_sampling"] = timed(
            sample, sampling, result.distribution
        )
        times[f"{label}_total"] = perf_counter() - start
        if label == "first":
            first_sampled = np.asarray(sampled)
        else:
            np.testing.assert_allclose(sampled, first_sampled, rtol=1e-12, atol=0)
        print(label, times, flush=True)
    return dict(
        method=type(method).__name__,
        rational_from_hold_generations=cutoff,
        times_seconds=times,
        likelihood=float(sampled[0]),
        log_likelihood=float(sampled[1]),
        conditional=float(sampled[2]),
        sample_mass=float(sampled[3]),
        platform=platform.platform(),
        device=str(jax.devices()[0]),
        jax=jax.__version__,
        dimension=192,
        rtol=1e-10,
        atol=1e-13,
    )


def main():
    """Profile each hold on the rational trajectory and time its FFT boundary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--initial", type=Path, help="Saved SD equilibrium on the oldest grid"
    )
    mode.add_argument(
        "--rational-from",
        type=int,
        help="Time the full demo using rational for holds at least this long and Sequential for shorter holds.",
    )
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)

    data = (
        Path(__file__).resolve().parents[1] / "docs/examples/data/schiffels_durbin.tsv"
    )
    dates, sizes = np.loadtxt(data, skiprows=1).T
    keep = dates >= 252
    dates = np.rint(dates[keep]).astype(int)
    sizes = np.rint(sizes[keep]).astype(int).tolist()
    durations = (-np.diff(dates)).tolist()
    history = drifft.Demography(pop_sizes=sizes, generations=durations)
    start = perf_counter()
    geometry, geometry_seconds = timed(
        history.prepare,
        backend_factory=drifft.Banded,
        boundary_backend_factory=drifft.FFT,
    )
    frequency = drifft.Composition(
        drifft.Mutation(1e-8, 1e-8), drifft.AdditiveSelection(2e-4)
    )
    rational = drifft.RationalKrylov(dimension=192, rtol=1e-10, atol=1e-13)
    if args.rational_from is not None:
        report = end_to_end(
            geometry, frequency, rational, args.rational_from, geometry_seconds, start
        )
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return
    sequential = drifft.Sequential()
    if args.initial:
        state = jnp.asarray(np.load(args.initial))
    else:
        model = drifft.DemographicTransition(geometry, frequency, method=rational)
        state = model.equilibrium_distribution(restart=400, rtol=1e-5, atol=1e-13)
    jax.block_until_ready(state)
    rows = []
    for i, (source, dest, duration) in enumerate(
        zip(sizes[:-1], sizes[1:], durations, strict=True)
    ):
        backend = geometry[source]
        assert isinstance(backend, drifft.Banded)
        kwargs = dict(frequency_map=frequency, generations=duration - 1, throw=False)
        outputs = {}
        times = {}
        methods = (rational, sequential) if i % 2 == 0 else (sequential, rational)
        for method in methods:
            name = type(method).__name__
            timed(method.advance, backend, state, **kwargs)
            result, seconds = timed(method.advance, backend, state, **kwargs)
            if not bool(result.converged):
                raise RuntimeError(f"{name} failed at interval {i}")
            outputs[name] = result
            times[name] = seconds
        reference = outputs["Sequential"].distribution
        result = outputs["RationalKrylov"]
        error = float(jnp.abs(result.distribution - reference).sum())
        boundary = drifft.Transition(
            geometry._boundary_backends[dest], frequency, source_pop_size=source
        )
        timed(boundary.advance, result.distribution)
        state, boundary_time = timed(boundary.advance, result.distribution)
        rows.append(
            dict(
                index=i,
                source=source,
                dest=dest,
                hold=duration - 1,
                reduced_nodes=backend.nodes.size,
                warm_seconds=times,
                boundary_seconds=boundary_time,
                l1_to_sequential=error,
                rational_error_estimate=float(result.error_estimate),
            )
        )
        print(i, source, duration - 1, times, flush=True)
    sampling = drifft.HypergeometricSampling(
        pop_size=sizes[-1], sample_size=50, accuracy=1e-10
    )
    law = np.asarray(sampling.advance(state))
    report = dict(
        platform=platform.platform(),
        device=str(jax.devices()[0]),
        jax=jax.__version__,
        dimension=192,
        rtol=1e-10,
        atol=1e-13,
        likelihood=float(law[5]),
        rows=rows,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
