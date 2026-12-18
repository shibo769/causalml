# FARMA scalability check for CausalML issue 1140

[Discussion](https://github.com/uber/causalml/issues/1140#issuecomment-7797499196) · [FARMA paper](https://arxiv.org/abs/2611.03167)

This is a local prototype and timing study. The trial is synthetic. No industry data, participant records or external model weights are included. The benchmark described in [the follow-up comment](https://github.com/uber/causalml/issues/1140#issuecomment-7829370760) uses the standalone two-pass implementation here.

## What ran

Each data row contains a randomized binary assignment, one continuous outcome, 240 baseline measurements and 320 mediator measurements. All 562 values are little-endian float64. The largest file contains 4,496,000,000 bytes (4.19 GiB). The four sizes use nested prefixes of one dataset, with a fixed split seed. Each reported run measures the same dataset at that size. Repeating the timing does not produce independent statistical replications.

| Rows | Median seconds | Range, seconds | Max process peak, MiB | NDE | NIE | Total |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 0.258 | 0.255–0.288 | 79.7 | 0.2608 | 0.7397 | 1.0004 |
| 100,000 | 1.719 | 1.687–1.951 | 85.4 | 0.2528 | 0.7578 | 1.0107 |
| 500,000 | 8.960 | 8.864–9.365 | 122.6 | 0.2536 | 0.7482 | 1.0018 |
| 1,000,000 | 19.046 | 18.463–19.084 | 200.8 | 0.2536 | 0.7460 | 0.9995 |

The original in-memory SVD estimator at 10,000 rows took 0.706 seconds (median) with 146.1 MiB maximum peak working set. The largest absolute difference in all three means and three effects between the two paths at this size was below 1e-14. The original implementation was only timed at 10,000.

## Method and scope

The calculations follow the two-fold point estimation procedure in Algorithms 1–2 of Yadav, Bo, Ghassami and Mukherjee. The original `farma.py` uses an SVD on centered training rows. In `stream_farma.py`, the first pass merges centered cross-products separately by panel and fold. An eigendecomposition of each small scatter matrix yields the same leading subspace up to arbitrary signs and rotations when identifiable. The second pass projects the original rows on the directions from the opposite fold. The existing arm-specific least squares code computes the three means. Normalizing the basis by the square root of the panel width matches the SVD path.

The 4,096-row blocks avoid holding both full panels in RAM. The algorithm still retains factors and outcome data in memory and uses matrices quadratic in each panel width. The measured scaling is for increasing n at fixed widths and ranks, with dominant projection training cost of order n(p² + q²) and eigendecomposition cost of order p³ + q³. Ill-conditioned or extremely wide panels may favor direct or truncated SVD. No extrapolation to tens of thousands of features, automatic factor selection, confidence intervals, or MediEncoder training is intended.

## Timing protocol

Windows, AMD Ryzen 7 7840HS, Python 3.12.14, NumPy 2.3.5 using OpenBLAS, with the BLAS and OpenMP thread limits set to four. The controller launched a fresh process per fit. File reads, validation, the split, direction learning, projection and regression are timed using perf_counter. Imports, interpreter startup and input construction are excluded. Generating the single file took 22.8 s separately. Disk cache was not flushed. The system may cache pages between runs.

The memory statistic is the largest Windows PeakWorkingSetSize in three fresh processes. It includes the interpreter and NumPy, excludes the separate generator, and does not count the OS file cache as process memory. The file itself occupies 4.19 GiB on disk. A binary MiB is 1,048,576 bytes.

## Data-generating process

The data seed is 20261217. X1, X2, X3, U, V and E are mutually independent standard normal variables. A is an independent fair binary draw. The latent factors and outcome are

```text
M1 = 0.4 X1 + 0.2 X3 + 0.75 A + U
M2 = 0.3 X2 - 0.2 X3 + 0.50 A + V
Y  = 0.5 X1 + 0.2 X2 - 0.1 X3 + 0.25 A
     + (0.4 + 0.4 A) M1 + (0.2 + 0.1 A) M2 + E
```

Each baseline factor has 80 proxies, each mediator factor 160. Each proxy equals its factor plus independent standard normal noise. Only the proxy panels, treatment and outcome are supplied. The fixed working ranks (3, 2) are correct by construction. The population natural direct effect is 0.25, the joint indirect effect is 0.75 × 0.8 + 0.50 × 0.3 = 0.75, and the total effect is 1. These signal strengths and known ranks make this a favorable numerical check. This does not establish finite-sample bias, coverage or causal identification in an industry experiment.

## Reproduction

With Python 3.12 and NumPy 2.3.5, run the commands below from `benchmarks/farma/` on this branch. Use a fresh copy for the benchmark. The generator and timing writer refuse to overwrite existing files. The generated panel requires about 4.5 GB of temporary disk space. Remove that generated binary after checking the results.

```bash
python -m unittest -v
python generate.py
python benchmark.py --svd
python summarize.py
```

The archived results in `measured/` include all 15 timings, their summary and the output of 14 passing unit tests. The 10 original tests use `simulate.py` and `rank_one_example.py`, which reproduce the earlier small rank-one example. The larger performance study uses `generate.py` only. Four additional tests cover agreement across block sizes and split seeds, file truncation, missing values and numerical rank.

## Public experiment screening

- [Corrected Criteo Uplift](https://ailab.criteo.com/criteo-uplift-prediction-dataset/) has 13,979,592 rows. The [original paper](https://lig-pimlig.liglab.fr/_amini/Publis/large-scale-benchmark.pdf) describes visits and conversions in the same two-week window. The released fields do not give a time-ordered high-dimensional mediator panel. A semi-synthetic study could retain treatment assignment and baseline data, adding generated mediator measurements and a continuous outcome with a known mechanism.
- [Meituan MT-LIFT](https://mtdjdsp.github.io/MT-LIFT/) has 5,541,842 records, five treatment labels, 99 anonymized features, click and conversion. Check user independence, feature timing and the comparison of two arms first. Treating arbitrary features as post-treatment mediators would lack justification.
- [24 Hour Fitness StepUp](https://www.cmu.edu/dietrich/sds/docs/loewenstein/megastudies.pdf) includes 61,293 analyzed participants over 54 conditions. The paper describes a year of earlier visits, a four-week intervention, later visits and 27 assignment cohorts. [Deidentified data per the paper](https://osf.io/9av87/?view_only=8bb9282111c24f81a19c2237e7d7eba3). Verify release granularity, comparable arms, cohort assignment and model assumptions before using attendance as a longitudinal mediation example.

These are documentation-based candidates. No fit on those datasets is included.
