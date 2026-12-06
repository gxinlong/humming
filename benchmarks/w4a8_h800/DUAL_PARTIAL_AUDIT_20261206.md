# Dual-partial instruction and issue audit

Current branch: `feat/0.1.18-dev`. Retained recommendation:
`ad394e76ee6876412c77f548d8bdb61b102a8d72`, CTA 96x128x128, eight stages,
single stream, vector output; previously validated at about 1.245 ms. The
library-wide heuristic remains unchanged. No push was requested or performed.

## What caused the instruction reduction?

The old comparison changed more than partial count. Controlled decomposition:

| Change | Hardware instructions removed |
|---|---:|
| Fully unroll single-partial loop | 52.041792M |
| Single -> dual, matching full unroll and slab schedule | 0.112619M |
| Dual slab -> dual batch conversion, fewer fences | 14.417941M |
| Total previously attributed to dual partial | 66.572352M |

The first change explains 78.17% of the reduction. The third is almost exactly
four fewer WARPGROUP.ARRIVE instructions per K128 group. QGMMA, scale FFMA,
LDS.128, TMA and integer conversion work do not decrease. Two partials remove
an accumulator reuse dependency; they do not intrinsically remove arithmetic.

## Why did issue-active decrease?

Issue-active measures issuing cycles relative to active scheduler cycles. Its
decline cannot itself be the explanation for a slowdown. Full unrolling alone
improves graph time from 1.400101 to 1.362754 ms while reducing issue-active
from 54.60% to 52.62%: fewer overhead instructions can lower both time and issue.

After matching full unroll and slab conversion, single and dual execute almost
the same number of instructions (565.456M / 565.344M). Dual's issue-active then
falls 52.62% -> 48.23%, active SMSP cycles rise 9.09%, and graph time increases
1.362754 -> 1.441710 ms. This is actual additional waiting, rather than just a
smaller instruction numerator. Spill, launch allocation and weight-load count
do not change. Total dispatch-stall samples are misleading here: issue-idle
dispatch samples decrease; barrier and predicate dependencies increase.

## A proven overlap defect and an isolated improvement

The dual slab SASS marks each K32 QGMMA separately but waits with pending<=1.
Explicit K32 commits plus pending<=4 preserve an entire newer K128 partial
while scaling the old one. Source implementation and validation are committed
as `48aea8d447f75b133b8570577cee7c2c76e47e6c`.

A causal control uses the exact new binary and changes only 31 immediate bytes
from wait4 to wait1. Register allocation, instructions and scheduling are
identical. Seven alternating timing blocks give:

| Metric | wait1 control | wait4 |
|---|---:|---:|
| Graph mean | 1.438941 ms | 1.408017 ms |
| Executed instructions | 565,343,760 | 565,343,760 |
| Issue-active | 48.58% | 49.89% |
| Eligible warps / active cycle | 0.7672 | 0.8250 |
| Issue-idle barrier samples / all samples | 8.03% | 1.82% |

This recovers 2.15% without reducing instruction count. A separate five-way
batch also improves original dual slab 1.439272 -> 1.402232 ms. The new source
passes full original-output bitwise comparison, two additional seeds, empty
and boundary routes, memcheck and synccheck. It is an archived experimental
improvement and still trails the matched single-partial control and retained
96-wide recommendation.

The over-wait defect applies to the slab-interleaved variant. The plain batch
variant has one hardware marker per K128 group, so this explanation must not be
silently extended to it. Its remaining exposed work includes conversion bursts
and ready predicates scheduled ahead of old-partial scale. At plain PCs 0x3d30
and 0x3d40, a future-stage TRYWAIT/predicate-dependent branch precedes old-partial
FFMAs beginning at 0x3da0. Producer slot waits also remain on the path.

`mbarrier.try_wait` can suspend before returning; predicate success does not
prove the slot was ready on entry. Current NCU samples locate these dependencies
but do not quantify pure query cost versus actual unready duration. The 80%
DRAM/Tensor or 0.8 ms target is not reached, and no impossibility claim is made.

At fixed tile, two partials do not reduce mathematical weight reuse. The earlier
96-to-64 tile change does; it is separate from this audit. If reuse means
operand-register overwrites, independent live ranges solve that specific hazard
without eliminating scalar conversion, group waits or ring dependencies.

## Versioned evidence

- `b5016d872fbb0c8efa66b3510e2bb9f0bacc241a`: [initial instruction and PC audit](experiments/20261206_dual_instruction_audit/REPORT.md).
- `00b166f3d43497ef516d38bafdb6033419d25140`: [matched full-unroll control](experiments/20261206_dual_matched_unroll/REPORT.md).
- `48aea8d447f75b133b8570577cee7c2c76e47e6c`: [explicit K32 groups, binary control and validation](experiments/20261206_dual_explicit_k32_groups/REPORT.md).

Full NCU/CUBIN artifacts: `/gxl-workspace/humming_dual_audit_20261206`, with
configuration, small results and SHA256 manifests archived in the experiment
directories. All graph results use ten warmups and 100 complete replays per
event interval; NCU profiling is separate. GPU identity and fixture hashes are
included in every benchmark result.
