# Down projection: accepted multi-BM transfer

Parent: `feat/0.1.18-dev` at `7bb2409932e3bab52247dbafd674e1d8664af74c`.
Disposition: accepted after four independent 11-block paired series, full-output correctness,
route/boundary checks and all three sanitizers. No remote push is requested.

## Result

The installed Down path measures **0.631 ms at 128 CTAs / 0.627 ms at 132 CTAs**, versus
**0.699 ms** for explicit 96x128x128/eight stages and **0.807 ms** for the current
Down heuristic (96x128x128/four stages). This is a controlled synthetic-value benchmark
with the user-confirmed real routing counts, not a reconstruction of the trace's unknown
92-element configs tensor. No claim about the original Down launch selection is made.

All entries below are unprofiled complete-call GPU block means, in milliseconds.

| Series | Fixed 96x128 S8 | Current heuristic S4 | Fixed 96x256 S6 | Multi-BM 128 CTAs | Multi-BM 132 CTAs |
|---|---:|---:|---:|---:|---:|
| paired_seed07 | 0.707480 | 0.812642 | 0.687146 | 0.629521 | 0.627523 |
| paired_seed13 | 0.698048 | 0.812395 | 0.679282 | 0.623382 | 0.620145 |
| generic_seed17 | 0.695827 | 0.809762 | 0.688560 | 0.627314 | 0.623011 |
| installed_seed19 | 0.698894 | 0.807359 | 0.690343 | 0.630773 | 0.626537 |

Across the four series, 128 CTAs reduce time by **9.75%-11.02%** versus S8 and
**21.87%-23.27%** versus the heuristic. The 132-CTA variant reduces time by
**10.35%-11.30%** and **22.40%-23.67%**, respectively. Both win every matched block
against either baseline (44/44 each), and also every block against the BN256 S6
fixed-tile control. Each series uses its own control; no normalization to the historical
gate/up 1.415 ms is applied. The constructor's existing default remains 128 CTAs;
132 remains explicitly selectable and has the lower mean for this Down route.

## What changed

- Extend the opt-in `MultiTileGroupedKernel` binding to exactly two supported `(N,K)`
  pairs: gate/up `(2048,4096)` and Down `(4096,1024)`. Generate the problem context,
  transformed tensor validation and TMA descriptor dimensions/byte strides from N/K.
- Preserve BM32/48/64/80/96, BN256, BK128, six stages, consumer unroll=1, one partial
  accumulator, 384 threads and producer/consumer register limits 40/232. Tail BM is
  selected by ceil into the same tuple. Fixed-stride task IDs, expert locality and the
  continuous physical shared ring are unchanged; no cost-prefix preprocessing is added.
- Replace the unused Stream-K slice-length literal 32 with `ProblemShape::K / BlockShape::K`.
  This does not alter the generated native text on either supported shape.
- Add a standalone Down reproduction script, real route fixture and compact evidence.
  The global heuristic and automatic operator dispatch remain unchanged: this is an opt-in path.

## Workload and measurement

The user confirms reuse of the 512 PP0/layer6 expert counts. M=40960, N=4096, K=1024.
Input FP8 `[40960,1024]`, transformed UInt4 packed in int32 `[512,16,32768]`, group-128
BF16 scales `[512,8,4096]`, output BF16 `[40960,4096]`, int32 offsets `[513]` and
int32 locks `[1024]` match the supplied shapes and contiguous strides. Values use the
gate/up script's random BF16-to-FP8 activations, signed INT4 bytes converted with XOR
0x88, BF16 weight scales in [0.005,0.025], and FP32 input scale 0.125.
The controlled wrapper uses top_k=1, valid_shape_m=40960 and the launcher's default
should_check_tensor=True; these are explicitly chosen, not recovered trace scalar values.

Each CUDA Graph contains one complete GEMM call, including scheduling and output.
Ten warmups precede 100 replays between two CUDA events, followed by one synchronization.
Implementation order reverses each block; 11 blocks per seed, seeds 20261207/13/17/19.
Packing, JIT, graph capture, correctness and profiling are outside timing. Exclusivity is
checked before and after timing blocks. The pre-existing keepalive supervisor (PID 60)
and workers are preserved; temporary bursts finish naturally before runs start.

Host `slime_dev1`, editable `/gxl-workspace/github/humming`, activation
`/opt/sglang-cu130/bin/activate`, PyTorch 2.14.1+cu130, NVRTC 12.9 at
`/usr/local/cuda/lib64/libnvrtc.so`, NCU 2025.2.1. GPU UUID
`GPU-0d751894-d656-ec9a-8dbd-6c27da830c5a`, SM90, 132 SMs, approximately 80 GB.
The user identifies this as H800; the driver labels it L20Y. Results refer to that exact GPU.
GPU clocks/power/temperature are retained per run in the result JSONs.

## Correctness, SASS and regressions

- Every variant matches explicit Humming bitwise across all **167,772,160** output values.
  Independent FP32 samples check 16 values at rtol=.015, atol=.012. This is not a full FP32 check.
- Reverse, uniform, shuffled, boundary-heavy and sparse-tail routes pass after mutating
  the device offsets without recapturing the graphs. Small-row empty/boundary probes pass.
- Compute Sanitizer memcheck, racecheck and synccheck report zero errors/hazards on the
  full real route (filtered to the multi-BM kernel, one instrumented launch per tool).
- Multi-BM SASS: maximum live GPR count 218, highest register R217, stack/local=0,
  no LDL/STL, 168 launch-register metadata with dynamic 40/232 role redistribution.
  All WGMMA waits remain wait_group 0; the 20 static wait sites span five compiled paths,
  not 20 waits per stage. NCU also records zero local loads/stores.
- Final Down binding and the initial isolated Down candidate have identical `.text` hashes.
  Profiling's lineinfo builds have identical native text to timed builds. Gate/up native
  text is byte-identical to the previously retained version; hashes are in
  `evidence/native_equivalence.json`.
- Installed gate/up smoke/performance regression: all output values bitwise equal;
  three blocks measure 1.219 ms fixed S8 versus 1.114/1.121 ms multi-BM 128/132.
- Separate traces contain exactly ten `humming_multitile` kernels for ten replays,
  all on one stream. No offset-preparation kernel appears inside the measured call.
- Python AST and `git diff --check` pass. Ruff was unavailable in the active environment;
  no Ruff pass is claimed. Initial harness-only config/API mistakes were fixed before
  numerical or timing results; failed logs remain in the isolated experiment directory.

## Padding and interpretation

The route contains 661 logical M segments. Tail-selected BM histogram:
32:127, 48:85, 64:128, 80:98, 96:223. Padded rows fall from **63456 to 45584**,
or **54.92% to 11.29%** extra work relative to 40960 real rows; executed padded
GEMM work falls 28.16%. With BN256 there are 16 N tiles, hence **10576 output tasks**,
each with eight K steps. Gate/up instead has eight N tiles and 32 K steps.
Static padded-work max/mean across CTAs is 1.047 at grid128 and 1.095 at grid132;
this cost estimate alone does not predict the faster measured grid.

Separate full/source NCU captures use base-clock control and kernel replay/cache control;
their durations must not replace the unprofiled CUDA Graph table.

| NCU metric | Fixed S8, grid132 | Multi-BM, grid128 |
|---|---:|---:|
| DRAM activity (% elapsed peak) | 56.53 | 60.57 |
| Tensor pipe activity (% elapsed peak) | 43.77 | 32.15 |
| Issue active (% active-cycle peak) | 51.69 | 50.79 |
| L2 sector hit rate (%) | 61.22 | 42.61 |
| DRAM bytes read (GB, decimal) | 1.168 | 1.227 |
| Executed instructions (million) | 299.33 | 276.34 |
| Eligible warps per active scheduler cycle | 0.795 | 0.732 |

The useful output is identical while padded arithmetic and total instructions decrease;
lower Tensor activity is therefore compatible with faster useful-work throughput.
DRAM traffic does not decrease: cache behavior and BN change as well, so padding alone
is not a byte-traffic model. Both paths admit one CTA/SM under register/shared constraints
and show ~18.75% active-warp occupancy on active SMs. Source-correlated long-scoreboard
samples concentrate at the **producer's slot-free barrier** (`g2s_pipeline.cuh:396`),
not proof of a late consumer TMA-ready query. WGMMA wait_group 0 remains a sampled
barrier hotspot. The multi-path no-instruction sample count rises (852 to 2432), while
dispatch-stall samples fall (5136 to 3123); these are sampled counts from separate
profiles, not exposed cycle latencies or a causal proof by themselves. SASS windows
and source attribution are archived for inspection.

Neither profiled utilization reaches 80%. Down complete-call time is below 0.8 ms,
but its useful GEMM work is 343.60 GFLOPs, half this thread's gate/up workload.
This result does **not** establish the original gate/up 0.8 ms target or a hardware ceiling.

## Reproduce

```bash
ssh slime_dev1
source /opt/sglang-cu130/bin/activate
cd /gxl-workspace/github/humming
CUDA_VISIBLE_DEVICES=0 python -u \
  benchmarks/w4a8_h800/experiments/20261207_down_multibm/bench.py \
  --seed 20261219 --rounds 11 --output /tmp/down_paired_new.json
```

Use a new output path. The script reconstructs inputs, transforms weights outside timing,
checks output equality and runs the five configurations from the installed editable package.
For diagnosis/rejected-harness history, retain `/gxl-workspace/humming_down_multibm_20261207`:
`payload/compile.py`, `audit_sass.py`, `bench_down.py`, `validate.py`, `profile_run.py`
and `analyze_profile.py`, frozen base/candidate headers, configs and full logs.
`evidence/external_artifacts.json` records CUBIN/NCU/trace paths, sizes and SHA-256 hashes.
Large binaries/reports are intentionally external to Git; compact results, source hashes,
SASS audits and profile metrics are committed with this report.
