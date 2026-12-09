# Corrected Toeplitz CPU measurements

This comparison measures raw corrected and stored-band forward actions on the same grouped Wright–Fisher geometry. Both use 128 singleton counts per boundary, resolution 0.5 and a binomial window tail tolerance of 1e-12. Orders 4, 8 and 12 refer to the total degree of the finite diagonal–Toeplitz–diagonal expansion. Row-mass matching is disabled.

The CPU timings use JAX in float64 on macOS arm64. Each median covers three synchronized executions after compilation and warm-up. A timed call applies the complete reduced operator to a mixture of two point masses and a uniform distribution, with all iterates kept on device. The full count-space projection and reconstruction are outside the timed region. The JSON files record compilation, geometry construction, parameter-dependent preparation, retained operator array bytes and each timing sample. The byte counts exclude XLA temporaries and count-space reconstruction data.

## Accuracy references

Every interior representative row was compared with exact-law binomial probabilities aggregated over the same destination groups. The primary reference starts at the binomial mode, computes probabilities in both directions by recurrence, sums by group, and normalizes the resulting reference probabilities. The production operator receives no normalization or clipping. A second reference uses SciPy CDF differences below the mean and survival differences above it. A 60-digit decimal recurrence independently checks the source row with the largest core error against the CDF reference. Its two outward sums stop below 1e-50 times the central probability, bounding the omitted unnormalized mass by the number of copies times 1e-50.

The tabulated maximum core row L1 is over interior source and destination groups. Boundary/interface probabilities are included in the full-row L1 reported in JSON. The mixture-error column compares reduced distributions against Banded after 100 applications, so it includes both backends' floating-point errors. Condensation bias relative to the original count chain is shared by both methods.

## CPU results

| Gene copies | Selection | Backend | Core groups checked | Maximum core row L1 | 100-step mixture L1 | One action (ms) | 100 actions (ms) | Operator (MB) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 6,000 | 0.0 | Banded | 397 | 6.44e-13 | 0 | 0.11 | 7.07 | 0.438 |
| 6,000 | 0.0 | Corrected, Q=4 | 397 | 3.93e-06 | 2.3e-07 | 0.18 | 12.54 | 0.439 |
| 6,000 | 0.0 | Corrected, Q=8 | 397 | 5.25e-10 | 4.65e-12 | 0.31 | 20.67 | 0.705 |
| 6,000 | 0.0 | Corrected, Q=12 | 397 | 1.24e-13 | 2.08e-12 | 0.51 | 44.25 | 1.124 |
| 64,000 | 0.0 | Banded | 1,499 | 7e-12 | 0 | 0.19 | 8.99 | 0.779 |
| 64,000 | 0.0 | Corrected, Q=4 | 1,499 | 2.39e-07 | 2.55e-09 | 0.39 | 25.84 | 0.767 |
| 64,000 | 0.0 | Corrected, Q=8 | 1,499 | 7.16e-11 | 1.09e-11 | 0.82 | 61.21 | 1.756 |
| 64,000 | 0.0 | Corrected, Q=12 | 1,499 | 1.18e-13 | 1.05e-11 | 1.32 | 123.29 | 3.322 |
| 64,000 | 0.05 | Banded | 1,499 | 7.83e-12 | 0 | 0.20 | 14.32 | 0.909 |
| 64,000 | 0.05 | Corrected, Q=8 | 1,499 | 4.96e-09 | 4.87e-11 | 0.97 | 64.68 | 1.779 |
| 64,000 | 0.05 | Corrected, Q=12 | 1,499 | 8.68e-13 | 9.11e-12 | 1.46 | 310.23 | 3.344 |

At 64,000 copies the neutral order-12 maximum occurred at source count 3,731. The SciPy CDF comparison gave 3.27e-12 at count 21,569, where the decimal recurrence gave 2.56e-14. The large CDF discrepancy at that row comes from the reference evaluation. Under selection the maximum order-12 error against the normalized PMF recurrence was 8.68e-13 at count 63,792. The smallest coefficient observed across the two order-12 runs was -1.94e-16.

In an earlier implementation of the same expansion, a direct grouped convolution took 36.6 s for 100 neutral order-8 actions at 64,000 copies on this machine. These runs show the gain from sharing FFTs across the Toeplitz kernels. The stored band remained faster in every matched comparison in the table. The two implementations were timed separately, and timings can vary across runs.

## Historical reproduction (checkout a2a0c87)

Run these commands from the checkout with JAX x64 available. The script enables float64 and selects CPU. Both commands check all interior rows. By default the script probes nine evenly spaced interior groups.

```bash
uv run python benchmarks/compare_toeplitz.py --copies 6000 64000 --orders 4 8 12 --all-rows --output benchmarks/corrected_toeplitz_cpu.json
uv run python benchmarks/compare_toeplitz.py --copies 64000 --orders 8 12 --steps 100 --selection .05 --max-shift-sd 4 --all-rows --output benchmarks/corrected_toeplitz_selected_cpu.json
```

The selected run uses underdominance strength 0.05 and a wider envelope on both backends. The raw reports record the JAX version, platform, all individual warm samples and all reference comparisons. [Neutral results](corrected_toeplitz_cpu.json) · [Selected results](corrected_toeplitz_selected_cpu.json)
