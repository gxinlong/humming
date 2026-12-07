# Fixed-stride, tail-only multi-BM grouped GEMM

Disposition: accepted opt-in implementation on `feat/0.1.18-dev`, based on
`748433a7e53d6ab8365929ce11c5763baf4192b9`. The global GEMM heuristic is unchanged.
Failed expanded-loop code remains in the isolated experiment directory and is
not part of this development-branch implementation.

## Result and measurement scope

On the requested GPU, the final installed implementation is consistently faster
than both the retained fixed tile and the previous experimental six-bucket
single-launch kernel in two fresh 11-round alternating series:

| Seed | Retained 96x128x128/8 | Previous six-bucket single launch | New 128 CTA | New 132 CTA |
|---|---:|---:|---:|---:|
| 20261213 | 1.227688 ms | 1.126628 ms | **1.109932 ms** | 1.118885 ms |
| 20261217 | 1.223788 ms | 1.136522 ms | **1.116701 ms** | not repeated |

This is 9.59% / 8.75% lower latency than the retained fixed tile and 1.48% /
1.74% lower than the old six-bucket single launch. The new path beats the latter
in 20 of 22 paired blocks. Earlier prototype/integration means and all raw
paired arrays are retained in `evidence/`. Select 128 CTAs by default, while
keeping 132 available; this is a workload-specific choice, not a universal grid
rule. A separate three-round reproduction smoke also passed; its grid ordering
varied, and it is not used to replace the longer comparison above.

Each graph captures one complete GEMM call, including GPU expert lookup and
task scheduling. Each timing block warms up 10 times and times 100 replays with
CUDA events and one final synchronization. Candidates alternate order. Weight
conversion, JIT, descriptor binding and numerical checks are outside timing.
No profiler is active during these measurements. The trace contains exactly
10 `humming_multitile` launches for 10 replays on one stream.

## What changed

- Logical scheduling remains BM96/BN256: each expert has `ceil(M_e/96)` row
  segments; each segment has eight output-column tasks. CTA i processes i,
  i+gridDim.x, and so on. The original incremental expert locator is reused.
  There is no task array, cost-prefix partition, global counter or planner
  launch. Initial CTA-local metadata synchronization is still required, as in
  the original scheduler.
- Each final expert segment chooses the smallest fitting BM from
  **32/48/64/80/96**. Non-tail segments use 96. BN256, BK128, one partial
  accumulator and six shared stages are fixed. Examples: 80->80,
  150->96+64, 300->96+96+96+32.
- All paths use a common physical BM96 stage and output allocation. Logical
  accumulator/output sizes remain specific to the actual BM. Dynamic shared
  memory is 232448 bytes (227 KiB); the driver reports zero static shared bytes.
- Producer and consumer ring indices/phases persist across every task and BM
  transition. Mbarriers are initialized once, with no type-switch invalidation
  or register-budget reset. Producer only changes the A tensor map and its
  expected transaction bytes; B and BS layouts are common. The existing
  per-tile K setup and epilogue synchronization remain.
- The Python `TILE_ROWS` tuple generates the device selection policy and also
  drives host TMA descriptor construction. GPU offsets are never copied to
  the CPU for dispatch. Routing may change in place between graph replays.
- The effective change beyond the first implementation is **consumer stage
  unroll=1**. This changes code expansion, not pipeline depth: the ring still
  contains six stages. Producer unroll also remains 1.

## Why the first version was slow

The six-way stage-unrolled prototype was correct and spill-free, but measured
1.428870 / 1.376298 ms at 128 / 132 CTAs in its first paired series. A forced
BM96 control using the same framework measured 1.228576 ms at 132 CTAs, matching
the native 96x256x128/six-stage control at 1.229273 ms. That isolated the major
regression to mixed-path execution rather than an unavoidable base-framework
penalty.

Reducing consumer unrolling from six to one cut `.text` from 250880 to 125440
bytes. Maximum live GPRs fell 228->218. Both versions have zero local loads and
stores and zero stack bytes; both keep only `wait_group 0`. Static wait-site
counts fall 80->20 because the loops are less duplicated, not because each
iteration omits a required wait. There are only two static mbarrier-init sites,
one producer register deallocation and one consumer allocation; no mbarrier
invalidation sites appear.

Matched NCU full/source captures show the large instruction-supply effect:

| Diagnostic metric | unroll 6 prototype | unroll 1 prototype |
|---|---:|---:|
| Source no-instruction stall samples | 23643 | 2183 |
| No-instruction stalls per active issue, full-report ratio | 1.30154 | 0.10887 |
| Issue active, percent of active cycles | 41.05% | 52.71% |
| DRAM active, percent of sustained elapsed peak | 57.38% | 73.47% |
| Tensor active, percent of sustained elapsed peak | 31.38% | 40.95% |
| Executed warp instructions | 438.57 M | 443.16 M |

The shorter loop actually executes slightly more instructions, yet runs much
faster. Together with the code-size intervention, this supports instruction
fetch/supply pressure as the main expanded-loop bottleneck. Stall samples are
not additive latency cycles, and the experiment also changes allocation and
scheduling; it does not prove a hardware throughput ceiling.

The installed policy-sharing cleanup changed uniform-branch scheduling, so it
was independently audited, revalidated and remeasured. Its native and line-info
`.text` hashes match each other. Final NCU reports DRAM **73.56%**, Tensor
**40.93%**, issue active **52.77%**, L2 hit **23.59%**, and zero executed local
loads/stores. Profiled duration (1.213856 ms) is diagnostic and must not replace
the unprofiled complete-call results above. The 80% / 0.8 ms target remains
unmet.

## Padding and remaining limits

The real trace has 40960 rows, 512 experts and 661 logical M segments. Execution
uses BM32/48/64/80/96 for 127/85/128/98/223 segments respectively, producing
5288 output tasks. Padded rows total **45584**, only **11.29%** above useful
rows, versus 63456 for fixed BM96 and 49920 for the old expert-level six buckets.
This removes 28.16% and 8.69% of their padded GEMM work, respectively. BM80 alone
removes 1568 padded rows compared with omitting that preset.

The static sum-BM workload has max/mean 1.112 at 128 CTAs and 1.164 at 132 CTAs.
These are padded arithmetic estimates, not measured CTA durations. Fixed stride
does not guarantee exact cost balance. NCU also reads 2.825 GB from DRAM versus
2.577 GB in the old six-bucket control, while its L2 hit rate falls from 38.94%
to 23.59%. This suggests locality remains a tradeoff of the changed task order
and tile policy; it is not an isolated proof of which scheduling detail causes
the extra traffic. Lower Tensor activity can coexist with faster useful work
because less padded work is executed.

## Correctness and safety

- Complete output comparisons: all **83886080 BF16 values bitwise identical**
  to retained Humming, with independent FP32 samples in the original harness.
- Fresh final seeds 20261213 and 20261217; five in-place route permutations,
  uniform, boundary and sparse-tail layouts; explicit int32 offset testing with
  small M, empty experts and 79/80/81 boundaries. Ordinary routing is int64.
- Final installed memcheck, racecheck and synccheck: zero errors/hazards.
- Native/line-info equality is checked for the profiled final version.
  Final live GPR maximum 218, runtime budgets 40/232; static launch register
  metadata 168 is not the maximum consumer register allocation.
- The ordinary fixed-tile native code is byte-identical before and after the
  guarded shared-layout changes; see evidence/default_native_equivalence.json.
  Python syntax, line lengths, evidence JSON and Git whitespace checks passed.
  Ruff was unavailable in the environment; a slow temporary download was
  stopped, so no Ruff pass is claimed.
- The pre-existing keepalive supervisor PID60 was preserved. No unrelated GPU
  process was stopped. Timing intervals require exclusive GPU ownership.

## Supported API and reproduction

This is an explicit opt-in kernel for the validated SM90 contract: 512 experts,
N2048/K4096, packed UInt4 weights, E4M3 activation, scalar FP32 input scale,
group-128 BF16 weight scales and BF16 output. Other contracts are rejected.
Use already-transformed Humming tensors. Prepare and bind outside graph capture:

```python
from humming.kernel.multitile import MultiTileGroupedKernel

kernel = MultiTileGroupedKernel(
    layer_config=layer.to_str(), compute_config=compute.to_str())
call = kernel.bind(inputs=a, outputs=d, input_scale=sa,
                   weight=weight, weight_scale=weight_scale,
                   expert_layout=offsets, grid_size=128)
call()  # one kernel on the current stream; capture this bound call
```

Offsets must be monotonic, start at zero, end at M, and describe disjoint expert
segments. Their values can change in place while the tensor shape/address stays
fixed. Rebind when addresses or the number of input rows change; retain the
bound call for the lifetime of captured graphs.

```bash
ssh slime_dev1
source /opt/sglang-cu130/bin/activate
cd /gxl-workspace/github/humming
CUDA_VISIBLE_DEVICES=0 HUMMING_NVRTC_PATH=/usr/local/cuda/lib64/libnvrtc.so \
  python -u benchmarks/w4a8_h800/experiments/20261207_fixed_stride_multibm/bench.py \
  --rounds 9 --seed 20261217 --output /tmp/humming_multibm_fresh.json
```

The reproduction script reuses the supplied archived workload builder and
requires its SGLang benchmark environment; it launches only Humming. It checks
full bitwise correctness and alternates the retained path and both grid sizes.
The previous six-bucket experimental control is frozen in the external workspace,
not installed as a production API.

Machine: slime_dev1 GPU0, UUID GPU-0d751894-d656-ec9a-8dbd-6c27da830c5a,
driver label L20Y/SM90/132 SMs (the requested H800 machine), PyTorch 2.14.1+cu130,
NVRTC12.9 at `/usr/local/cuda/lib64/libnvrtc.so`, NCU2025.2.1. Fixture SHA256:
`b7a64c0fa8f3b14d560aa0f0d25145f993ce5ebe3c1c92d2ed29873e1dfa2b54`.

Full sources, commands, raw runs, SASS/liveness, native/line-info CUBINs and NCU
reports: `/gxl-workspace/humming_fixed_stride_multibm_20261207`.
`evidence/external_artifacts.json` records large-artifact paths, sizes and hashes.
Local mirror: `profile/humming-fixed-stride-multibm-20261207` in the KDA workspace.
No model-level latency or throughput benefit is claimed.
