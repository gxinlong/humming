> Historical report, measured on 2026-12-05 and archived on 2026-12-06. Statements about uncommitted code or installation describe that historical point. The current disposition and corrections are in ../../HISTORY.md. External artifact links resolve on slime_dev1 under `/gxl-workspace/humming_h800_20261205`.

# Humming W4A8 grouped GEMM: measured optimization result

## Outcome

The installed opt-in implementation reduces the complete grouped GEMM from **1.430 ms to 1.156 ms**, a **19.14% time reduction / 1.237× speedup**, using seven alternating CUDA Graph timing blocks on the same GPU. Every output is bitwise equal to original Humming for the tested workload.

**The requested <=0.8 ms or >=80% Tensor Core utilization has not been achieved.** Whole concurrent-graph NCU reports **40.06% Tensor Core activity and 57.54% DRAM throughput**. The final implementation primarily removes padding work; it does not resolve the mainloop's issue/latency bottleneck. Another 30.8% time reduction is needed to reach 0.8 ms.

Changes are installed, uncommitted, in `slime_dev1:/gxl-workspace/github/humming`. Four files changed: `config/config.py`, `include/humming/scheduler.cuh`, `ops/gemm.py`, `ops/__init__.py`. Default dispatch is unchanged; call `ops.humming_gemm_bucketed` explicitly with the measured policy. See [README.md](/gxl-workspace/humming_h800_20261205/README.md) for the exact command and API example. [humming_bucketed.patch](/gxl-workspace/humming_h800_20261205/humming_bucketed.patch) is the review patch; [installed.patch](/gxl-workspace/humming_h800_20261205/installed.patch) is the actual checkout diff. Installed file hashes match the delivered candidate.

## Baseline alignment and measurement contract

- Historical user result: 1415.15 us (three blocks: 1392.40, 1436.18, 1416.87 us).
- Original Humming 0.1.20 wheel on the designated device: **1438.26 us**, 1.63% above history; original editable checkout: **1443.35 us**. Their entire outputs match bitwise.
- A subsequent same-process original configuration measured **1415.94 us** (`results/concurrent.json`); the final alternating baseline is **1429.84 us**. The 1.415 ms baseline is reproduced within observed clock/run variation, not assumed from an old profiler report.
- Immutable fixture SHA-256: `b7a64c0fa8f3b14d560aa0f0d25145f993ce5ebe3c1c92d2ed29873e1dfa2b54`.
- Exactly the historical `make_inputs`, seed 20261203: synthetic finite FP8 activations, packed INT4 weights, group-128 BF16 scales, BF16 output; real routing counts for 512 experts, 40960 rows, N=2048, K=4096. These are the historical synthetic tensor values with the captured routing, not captured production tensor values.
- Weight repacking, JIT, input creation and validation are outside timing, as in the historical script. No expanded FP8 weight cache, altered scales, cached outputs or CPU routing lookup is introduced.
- Each graph performs one **complete grouped GEMM**. Original: one GEMM kernel. Candidate: six GEMM kernels and stream fork/join dependencies. All six calls are inside the measured graph. Separate trace contains exactly 60 GEMM kernels for 10 complete replays, with no GPU copies/memsets in that region.
- Each block: 10 warmups, then 100 replays inside one CUDA-event interval, synchronization after the ending event. Seven alternating forward/reverse blocks per implementation in the final result. These are GPU block averages, not request-latency percentiles or model-level speedups.
- No profiler is enabled for the reported timing. GPU process exclusivity is checked before each block. Transient contention invalidated some exploratory measurements; those were rejected and the relevant candidates retested. No GPU clocks or power limits were changed.

## Final unprofiled complete-call timings

Source: [results/final_installed.json](/gxl-workspace/humming_h800_20261205/results/final_installed.json). The following uses the alternating `paired_times_us`, not each implementation's initial standalone warmup blocks.

| Implementation | Mean ms | Block sample stddev ms | Min–max ms |
|---|---:|---:|---:|
| historical | 1.429839 | 0.015374 | 1.408085–1.448540 |
| bucketed_hybrid_serial | 1.165256 | 0.009898 | 1.152522–1.179326 |
| bucketed_hybrid_concurrent | 1.156103 | 0.013619 | 1.135328–1.169174 |

## Environment and reproducibility

- Host: `slime_dev1`, hostname `lshb-qs-hrlt-22`; GPU 0 UUID `GPU-0d751894-d656-ec9a-8dbd-6c27da830c5a`.
- The user calls the card H800; the actual driver reports **NVIDIA L20Y**, SM90, 132 SMs, 81089 MiB, 50 MiB L2. Results apply to this measured device; the naming discrepancy was not silently replaced with another card.
- Driver 570.148.08, PyTorch 2.14.1+cu130, activated `/opt/sglang-cu130/bin/activate`.
- Editable Humming base revision `bb9f595d3bcecb6c241536aa0795528ffbfb7410`, package metadata 0.1.18. The historical wheel is 0.1.20.
- Humming's measured JIT uses **NVRTC 12.9**, despite the PyTorch CUDA 13.0 environment. No claim is made about a newer compiler's performance.
- Nsight Compute 2025.2.1; Compute Sanitizer 2025.2.1.0.
- Source hashes: [results/installed_source.sha256](/gxl-workspace/humming_h800_20261205/results/installed_source.sha256). Review-patch SHA-256: `9f8d7203143029b63cca9af9147f5dbcff608f6b73714f2e8a4cb02f741f0553`.

## Implementation

Each kernel reads the current GPU expert offsets and filters experts by an inclusive size range. Original offsets remain intact, so the kernels write disjoint original output rows. Filtering works with both scheduler traversal paths; the default range compiles out. A small public helper validates full, non-overlapping range coverage, requires contiguous grouped GEMM and disables Stream-K for the shared-lock concurrent path. It launches on caller-provided streams and joins them into the caller stream. Streams are created before graph capture.

All configurations use K tile 128, four stages, one CTA per SM, WGMMA, TMA, warp specialization, split issue/wait, and no Stream-K. The first four buckets use wider N tiles; the final bucket uses a larger M tile with 24 producer registers.

| Expert row count | CTA M×N×K | Warp M×N×K | Producer registers |
|---|---|---|---:|
| 1–32 | 32×256×128 | 32×32×128 | 40 |
| 33–48 | 48×256×128 | 48×32×128 | 40 |
| 49–64 | 64×256×128 | 64×32×128 | 40 |
| 65–96 | 96×256×128 | 96×32×128 | 40 |
| 97–128 | 128×128×128 | 128×16×128 | 40 |
| 129–INT32_MAX | 176×128×128 | 176×16×128 | 24 |

The original M=96 policy computes **63456 padded rows**; this policy computes **49920**, a **21.33% reduction**, while the 40960 real rows remain unchanged. Reduced padding explains why latency improves while the Tensor Core activity percentage does not rise. The implementation does not inflate padding to chase the utilization target.

## KDA loop and rejected candidates

The contract and promotion rules were written before source edits in `docs/draft.md` and `docs/plan.md`. All original-source experiments used isolated copies and cache directories. The original checkout was changed only after selecting and validating the final scheduler. Raw failures are preserved in `results/`; [candidates.jsonl](/gxl-workspace/humming_h800_20261205/candidates.jsonl) indexes the recorded candidates.

| Experiment | Observed result / reason |
|---|---|
| Ordinary tile/stage sweep | Best about 1.404 ms; insufficient gain alone. |
| Convert next INT4 group while current WGMMA runs | About 1.435 ms; little gain. |
| Dual group partial accumulators in a loop | About 1.670 ms. Compiler serialized WGMMA waits; NCU Tensor activity 35.40%. |
| Fully unrolled dual group pipeline | SASS retains `wait_group<1>`, but M=96 case introduces 2749760 local-load and 281280 local-store instructions. Best tuning about 1.392 ms; no promotion. |
| Producer-side INT4 conversion | Correct after fixing an experimental register-lifetime error, but >2.4 ms. Rejected. |
| Early consumer-buffer release | About 1.397 ms; insufficient stable gain. |
| Ordinary MMA instead of WGMMA | Best about 3.181 ms; rejected. |
| WGMMA without producer warp specialization | Best about 1.420 ms; rejected. |
| Within-CTA K partitioning | Retested best 1.469 ms; also changes rare BF16 rounding (relative RMSE ~1.87e-5). Final implementation retains bitwise equality. |
| Five size buckets | About 1.28 ms; useful first structural improvement. |
| Sixth bucket with M=176 for larger experts | About 1.21 ms with concurrent launches. |
| Hybrid N=256 for smaller buckets | Final about 1.15–1.16 ms. Selected. |
| Smaller grids, alternate raster orders, extra stages, Stream-K | Did not improve the selected policy; logs retained. |

## Profiling evidence

NCU times below include profiling effects and are **not** used as benchmark latency. Whole-graph mode preserves the concurrent workload; node mode isolates the six kernels for attribution. Both full and source-counter reports include line information. `PmSampling` was requested, but no PM time-series arrays appeared in the extracted metric names; no sampled-tail claim is made from those absent arrays.

| Metric | Original full kernel | Final whole concurrent graph |
|---|---:|---:|
| NCU duration | 1.565 ms | 1.345 ms |
| Tensor active / elapsed | 43.90% | 40.06% |
| DRAM throughput / peak | 49.86% | 57.54% |
| Eligible warps / scheduler active cycle | 0.766 | 0.727 |
| Issue-active fraction | 0.495 | 0.462 |
| Achieved warp occupancy | 18.75% | 18.75% |
| DRAM reads | 2.448 GB | 2.429 GB |
| DRAM writes | 0.168 GB | 0.165 GB |

The final isolated kernels have **zero local-memory spill load/store instructions**. Per-kernel attribution:

| Tile M×N | NCU duration us | Tensor active | Local loads |
|---|---:|---:|---:|
| 32×256 | 90.37 | 18.54% | 0 |
| 48×256 | 121.02 | 29.74% | 0 |
| 64×256 | 233.31 | 32.76% | 0 |
| 96×256 | 378.53 | 42.17% | 0 |
| 128×128 | 214.37 | 50.82% | 0 |
| 176×128 | 270.66 | 58.68% | 0 |

Source counters still identify `dequant_single.cuh:69`, `mainloop_arith.cuh:591–592`, WGMMA completion and producer/consumer barriers. The producer waiting at `g2s_pipeline.cuh:388` is not by itself proof of HBM saturation; it depends on consumer stage release. Average eligible warps remains below one and occupancy remains one persistent CTA per SM. Final whole-graph per-SM active cycles range from 1.718M to 1.754M around a 1.740M mean, so gross SM load imbalance is not the main remaining problem.

The final measured traffic is about **2.594 GB**. At unchanged traffic, 0.8 ms would require about **3.243 TB/s**, roughly **96.7%** of the ~3.35 TB/s sustained-peak denominator reported by these counters. This is a workload-specific traffic estimate, not a proof that the target is impossible; reducing traffic or changing the arithmetic pipeline could change it.

Reports: [whole graph](/gxl-workspace/humming_h800_20261205/profile/final-graph/reports/full.ncu-rep), [six kernels](/gxl-workspace/humming_h800_20261205/profile/final-full/reports/full.ncu-rep), [baseline source](/gxl-workspace/humming_h800_20261205/profile/baseline-source/reports/source.ncu-rep), [final source](/gxl-workspace/humming_h800_20261205/profile/final-source/reports/source.ncu-rep). JSON metric exports and per-source-line counters are adjacent under `analysis/`.

## Correctness and checks

- Every case compares all **83886080 BF16 output elements** against the original Humming configuration, after filling output with NaNs and replaying the captured graph.
- Seeds 20261203, 20261204 and 20261205 on the real routing distribution: sequential and concurrent candidates are bitwise equal, finite, relative RMSE 0, max absolute error 0.
- Uniform 80 rows/expert (several entirely empty buckets) and a distribution with empty experts plus boundaries around 32/48/64/96/128/192/256: bitwise equal. No routing distribution is baked into the kernel.
- Independent 16-element FP32 checks pass with the historical rtol 0.015 / atol 0.012. Full-output checks are against Humming, not a full FP32 GEMM.
- Memcheck on the boundary distribution: **0 errors**. Synccheck on original release and candidate separately: **0 errors**; installed baseline, serial and concurrent variants on boundary routing: **0 errors**.
- Synccheck initially overflowed its barrier tracker at automatic/64 capacity and aborted on the baseline. Rerunning with `--num-cuda-barriers 1024` resolved it; failing logs remain preserved. This is the capacity workaround documented by [NVIDIA Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#synccheck-support-for-cuda-barrier).
- Invalid bucket overlap, gaps, incomplete coverage and Stream-K are rejected before launch. Python syntax checks and `git diff --check` pass. Ruff is absent; an isolated install was attempted but the configured package source provided no distribution, so a Ruff pass is **not claimed**.
- The final installed source hashes match the local delivered files. Historical output files and traces were not overwritten. No running benchmark process is intentionally left behind.

## Remaining work

This is a useful measured improvement, **not completion of the requested performance target**. The main remaining issue is the register/latency tradeoff around group-128 scale promotion and INT4 conversion. The attempted double buffer shows that keeping two WGMMA groups alive can work at the SASS level, but its extra accumulator/register lifetime causes spills or loses occupancy. Further work should redesign accumulator ownership or promotion scheduling with a proven register budget, then recheck SASS, full-output correctness and complete-call timing. Testing a newer compiler is another controlled experiment, not an assumed fix. Model-level throughput, other shapes, production integration, and a universal auto-tuning policy are outside the evidence collected here.
