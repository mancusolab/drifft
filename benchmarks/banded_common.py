"""Shared fixtures and timing utilities for projected Banded benchmarks."""

import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import drifft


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
