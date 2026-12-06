# Explicit K32 groups recover part of dual-partial overlap

Parent: 00b166f3d43497ef516d38bafdb6033419d25140.
Disposition: retain as a validated isolated dual-partial improvement; do not
replace the faster installed CTA 96x128x128 eight-stage recommendation.
All new experiments use CTA 64x128x128, four stages and one stream. No tile,
thread-count, register-budget or stage-depth changes were made in this audit.

## Implementation and dependency

In the preceding dual slab implementation, each K32 QGMMA carries a `gsb0`
marker, while the source commits after four K32 operations and waits with
`WARPGROUP.DEPBAR.LE gsb0,0x1`. The batch-conversion implementation instead
marks only the fourth QGMMA. Therefore the two schedules do not retain the
same amount of asynchronous work merely because both source loops say wait1.

The source fix explicitly commits each K32 and uses `wgmma_wait<4>()` when
retiring the older of two K128 partials. Each partial comprises four groups;
at most eight are in flight. The old partial and its operands are protected
until its four groups finish. The final drain remains wait0. Final scale
accumulation order is unchanged. SASS has 128 QGMMA instructions, 31 wait4
instructions and one wait0; REG 168, STACK 0 and LOCAL 0.

Conceptual pending window, before a steady-state wait:

```text
older partial:  [K32 0][K32 1][K32 2][K32 3]
newer partial:  [K32 0][K32 1][K32 2][K32 3]

wait1: retire older + first 3 newer groups; at most last newer K32 remains.
wait4: retire older; up to all 4 newer K32 groups can remain during old scale.
```

These are upper bounds on retained work, not a claim that all four QGMMAs are
still executing when the wait returns. The source fix recompiles to different
register allocation and scheduling, so its timing alone is not a pure wait test.

## Same-binary causal control

Create a separate diagnostic CUBIN from the new implementation, changing only
the 31 wait4 immediates to wait1. This strengthens synchronization. Exactly 31
bytes differ; nvdisasm validates every other instruction, operand, register and
control attribute as identical. The original CUBIN is never overwritten.
`harness/patch_diagnostic.py` and `analysis/groups_wait1_control.json` preserve
the procedure, offsets and hashes. The binary control is diagnostic only.

Seven alternating blocks, each ten warmups and 100 complete graph replays:

| Metric | Same binary, wait1 control | wait4 |
|---|---:|---:|
| Graph mean | 1.438941389 ms | 1.408016837 ms |
| Hardware executed instructions | 565,343,760 | 565,343,760 |
| SMSP active cycles sum | 1,163,715,527 | 1,133,316,379 |
| Issue-active | 48.582262% | 49.885388% |
| Eligible warps / active SMSP cycle | 0.767205 | 0.824995 |
| Tensor active / elapsed | 39.287666% | 40.380743% |
| DRAM active / elapsed | 48.930056% | 50.125973% |
| Dynamic local loads/stores | 0 / 0 | 0 / 0 |

The graph improvement is 2.15%. NCU is separate from timing and uses base clock
policy. Issue-idle barrier samples decrease 11,469 -> 2,539 (8.03% -> 1.82% of
all respective samples). Consumer wait1 PCs such as 0xcd80 and 0x8e00 disappear
from the leading barrier hotspots with wait4. Dispatch-stall totals rise
6,391 -> 9,596 even though performance improves; issue-idle dispatch samples
decrease 839 -> 627. Total dispatch samples are not a causal latency measure.

This control establishes an actual over-wait contribution without relying on
register-bank speculation or changing instruction count.

## Same-batch comparison with the earlier variants

Five alternating blocks (separate from the seven-block binary control):

| Candidate | Graph mean |
|---|---:|
| Single slab, looped | 1.384101 ms |
| Single slab, fully unrolled | 1.358413 ms |
| Dual plain, fully unrolled | 1.427500 ms |
| Dual slab, original wait1 | 1.439272 ms |
| Dual slab, explicit K32 groups + wait4 | 1.402232 ms |

The new source recovers 2.57% against the original dual slab but still trails
the matched fully unrolled single by 3.23%. Do not promote it as a win over
the retained 96-wide eight-stage result (~1.245 ms), which is a different tile.
The 80% DRAM/Tensor or 0.8 ms objective remains unmet.

## Remaining exposed work and evidence limits

The wait-granularity issue applies to the slab-interleaved variant. The plain
batch-conversion variant already groups four QGMMAs under one `gsb0` marker;
do not assign the same over-wait defect to that variant. Its lower issue-active
also reflects the removal of address/fence instructions, plus exposed integer
conversion and barrier dependencies. At equal full unrolling, the plain path
shows more issue-idle math-pipe-throttle samples on LOP3/SHF conversion PCs.

SASS in the plain variant includes 0x3d00 QGMMA, 0x3d10 wait1, 0x3d20 old-slot
arrival, 0x3d30 next-stage TRYWAIT, 0x3d40 predicate-dependent BRA, then previous
partial scale FFMAs from 0x3da0. Thus a future ready check can delay register-only
scale work. Also, old-slot release remains downstream of preparing/issuing the
next group in the source. Two partial arrays alone do not remove this coupling.

Long-scoreboard samples concentrate at TRYWAIT-dependent branches: producer
0x20f0 (empty-slot barrier) and consumer ready checks. They identify barrier
dependencies, but do not split data-not-ready duration from query-return cost.
`mbarrier.try_wait` is potentially blocking; a successful predicate means ready
at return, not necessarily ready on entry. Therefore even the measured ~98.5%
producer fast-return predicate success must not be used to claim an already
empty slot at entry. See `groups_barrier_predicates.json` and NVIDIA PTX ISA:
https://docs.nvidia.com/cuda/archive/12.0.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-test-wait-mbarrier-try-wait

There is no demonstrated spill or occupancy regression: launch allocation is
unchanged, dynamic local traffic is zero, and both use one CTA per SM. None of
these observations proves a register-bank conflict or an 80% utilization ceiling.

## Validation

The original fixture and same-binary control compare all 83,886,080 outputs
bitwise against original Humming, with FP32 sampled checks. The source fix also
passes two fresh seeds (20261204/20261205), the boundary fixture containing
empty experts, memcheck and synccheck. Commands and exit codes are recorded in
`results/groups_validation_status.json`; synchronization checking uses
`--num-cuda-barriers 1024`. No sanitizer-based claim is made for arbitrary shapes
or a global library default: the source remains an isolated archived overlay.
