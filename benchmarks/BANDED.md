# Hard-assignment baseline measurements

These results use the former hard-assignment Banded implementation. The public backend now uses local Chebyshev projection.

## Same condensed operator

All three layouts aggregate the same representative binomial probabilities. The purely banded control keeps the singleton boundary groups and stores their coefficients in the same padded band as the interior. These neutral runs use 128 singleton counts per boundary, angular resolution 0.5 and a per-row tail budget of `1e-10`. Array storage uses decimal MB and includes operator index buffers. Row storage is the padded representative-by-count window used for assembly and final reconstruction.

| Gene copies | Groups | Core shape | Dense H (MB) | Hybrid H (MB) | Pure band H (MB) | Sampled rows (MB) | Geometry (MB) |
|---|---|---|---|---|---|---|---|
| 6000 | 653 | 397 × 36 | 3.411 | 0.425 | 0.653 | 3.453 | 0.093 |
| 16000 | 961 | 705 × 36 | 7.388 | 0.515 | 0.961 | 8.265 | 0.225 |
| 64000 | 1755 | 1499 × 36 | 24.640 | 0.750 | 1.755 | 30.144 | 0.829 |

Forward actions use the transpose of the represented matrix. Timings are synchronized medians over five executions, after compilation and one warm-up. The benchmark passes coefficients and mass as executable arguments and keeps intermediate reduced vectors on device.

| Gene copies | Dense 1 (ms) | Hybrid 1 (ms) | Dense 100 (ms) | Hybrid 100 (ms) | Pure band 100 (ms) | Hybrid vs dense L1 at 100 |
|---|---|---|---|---|---|---|
| 6000 | 0.22 | 0.09 | 25.70 | 5.83 | 7.82 | 1.29e-15 |
| 16000 | 0.74 | 0.19 | 75.69 | 6.31 | 11.51 | 5.89e-16 |
| 64000 | 2.03 | 0.23 | 418.09 | 10.03 | 23.30 | 1.30e-15 |

At 64,000 copies the hybrid uses 92,232 floating-point coefficients, including 5,500 in the interfaces. Dense storage took 41.7 times as long for 100 reduced forward actions. The sampled count windows take 30.144 MB. Both representations need those windows for the reconstruction in this experiment. A smaller reduced operator therefore translates to a smaller reduction in total persistent storage. XLA temporary allocations and host interpreter overhead are excluded from the byte counts.

| Gene copies | Prepare geometry (ms) | Sample rows (ms) | Aggregate hybrid (ms) | Aggregate dense (ms) | Group input (ms) | Reconstruct (ms) |
|---|---|---|---|---|---|---|
| 6000 | 20.37 | 0.60 | 1.11 | 1.92 | 0.06 | 0.50 |
| 16000 | 23.73 | 1.91 | 3.95 | 6.34 | 0.13 | 1.69 |
| 64000 | 38.22 | 6.44 | 13.71 | 22.78 | 0.34 | 4.90 |

Compilation times, all warm samples, interface shapes, pure band timings and the per-layout byte counts are recorded in [the storage results](banded_storage_cpu.json).

## End-to-end accuracy and timing

Each call uses the public `Sequential.advance` for 100 neutral generations. The input places mass 0.4 at count one, 0.4 at count `M // 3` and spreads the remaining 0.2 uniformly across counts. Geometry preparation is separate. Each warm call includes frequency-map binding, coefficient assembly where applicable, evolution and final reconstruction. At 256 copies the reference is the full SciPy binomial matrix power. At 6,000 copies the reference is FFT, with Jacobi as an independent numerical check. FFT and Jacobi use their default accuracy settings.

| Gene copies | Backend | Geometry (ms) | Compile (ms) | Warm (ms) | Distribution L1 error |
|---|---|---|---|---|---|
| 256 | FFT | 266.50 | 620.35 | 9.25 | 5.77e-13 |
| 256 | Jacobi | 1960.15 | 461.37 | 2.21 | 4.61e-14 |
| 256 | Banded (eta=0.5) | 35.12 | 639.42 | 2.68 | 2.5e-13 |
| 6000 | FFT | 491.22 | 698.51 | 150.99 | reference |
| 6000 | Jacobi | 1801.19 | 527.24 | 34.82 | 1.95e-12 |
| 6000 | Banded (eta=0.5) | 24.02 | 590.73 | 11.00 | 0.0273 |
| 6000 | Banded (eta=0.125) | 26.65 | 528.16 | 35.83 | 0.0232 |
| 6000 | Banded (eta=0.025) | 41.62 | 522.96 | 564.70 | 1.86e-12 |

At 6,000 copies, resolutions 0.5 and 0.125 miss the preselected L1 target of 0.01. Resolution 0.025 preserves every count as a singleton and meets the target at a higher warm cost than either FFT or Jacobi. At 256 copies the 128-count corners already preserve all counts. The experiment did not optimize resolution or reference-backend tolerances. [End-to-end results](banded_comparison_cpu.json)

## Grouping and tail error

At 256 copies the sweep varies one setting at a time. “Grouping row L1” compares full, untruncated binomial rows at true and representative frequencies, maximized over all source counts. “Lost tail” is the largest sum of omitted binomial tail probabilities at the representatives. Evolution errors are maxima over three starts tested separately, a delta at count one, a delta at count 85 and a uniform distribution.

| Corner size | Resolution | Tail budget | Grouping row L1 | Lost tail | 100-gen L1 | 10,000-gen L1 |
|---|---|---|---|---|---|---|
| 32 | 0.5 | 1e-04 | 0.24 | 8.41e-10 | 0.31 | 0.133 |
| 64 | 0.5 | 1e-04 | 0.227 | 8.41e-10 | 0.29 | 0.118 |
| 32 | 0.25 | 1e-04 | 0.15 | 8.41e-10 | 0.419 | 0.181 |
| 32 | 0.5 | 1e-07 | 0.24 | 5.32e-14 | 0.31 | 0.133 |
| 32 | 0.0625 | 1e-04 | 0 | 8.41e-10 | 4.74e-08 | 1.44e-07 |

Refining the resolution from 0.5 to 0.25 improves worst-case one-step row error but increases the observed long-run distribution error. Integer representatives introduce a systematic mean error for off-representative starts. Tightening the tail budget reduces the omitted row mass while leaving the measured grouping error unchanged. The final singleton configuration removes grouping error and exposes accumulated tail loss and roundoff. The raw sweep includes loss/fixation, mean frequency, heterozygosity, mass defects and signed expectations, with separate results at 1, 10, 100, 1,000, 5,000 and 10,000 generations. [Accuracy results](banded_sweep_cpu.json)

## Reproduce

Run from the repository root with the development environment installed. The recorded runs used JAX on CPU in float64, macOS 26.4.1 on arm64, Python 3.12.13, JAX and jaxlib 0.12.0.1, Equinox 0.13.8, Lineax 0.1.1, NumPy 2.5.4 and SciPy 1.18.1. Timings are single-machine observations and can vary with other workloads.

```bash
uv --cache-dir .cache/uv run --no-sync python benchmarks/compare_banded.py storage --output benchmarks/banded_storage_cpu.json
uv --cache-dir .cache/uv run --no-sync python benchmarks/compare_banded.py compare --refine 0.125 0.025 --output benchmarks/banded_comparison_cpu.json
uv --cache-dir .cache/uv run --no-sync python benchmarks/compare_banded.py sweep --tail 1e-4 --output benchmarks/banded_sweep_cpu.json
```

These measurements cover reduced propagation at all three requested sizes and end-to-end comparisons at 256 and 6,000 copies. They do not measure external fastDTWF, shifted solves or accelerator performance.
