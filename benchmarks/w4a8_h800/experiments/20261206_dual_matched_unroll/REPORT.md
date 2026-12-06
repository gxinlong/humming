# Matched full-unroll control for dual partial

Parent: b5016d872fbb0c8efa66b3510e2bb9f0bacc241a.
Disposition: diagnostic, not promoted over the retained 96-wide eight-stage setting.
Only change: `#pragma unroll` on the single-partial consumer outer cycle loop.
CTA 64x128x128, four stages, one stream, vector output and producer are unchanged.

## SASS and correctness gate

The single control contains 128 static QGMMA and 32 wait-group instructions,
REG 168, STACK 0, LOCAL 0. All four candidates pass bitwise comparison against
the original Humming output on all 83,886,080 elements and the 16-element FP32
reference check. NCU observes zero local loads/stores in all four variants.

## Fresh paired graph timing and independent NCU

The timing column is the mean of `paired_times_us`, five alternating blocks of
100 complete CUDA Graph replays after ten warmups. Sequential preliminary
`mean_us` values are not the paired result. NCU is a separate full-set capture.

| Candidate | Paired ms | Hardware instructions (M) | Issue active | SMSP active cycles sum (M) |
|---|---:|---:|---:|---:|
| Single, four-stage loop, slab conversion | 1.400101 | 617.498192 | 54.6012% | 1130.951897 |
| Single, fully unrolled, slab conversion | 1.362754 | 565.456400 | 52.6235% | 1074.563920 |
| Dual, fully unrolled, slab conversion | 1.441710 | 565.343781 | 48.2274% | 1172.277375 |
| Dual, fully unrolled, batch conversion | 1.419303 | 550.925840 | 47.4839% | 1160.269947 |

Full unrolling alone removes 52.041792M instructions, 78.17% of the previously
reported 66.572352M reduction. Matching full unrolling and slab conversion,
dual buffering removes only 0.112619M instructions (0.020%). Most deterministic
arithmetic and load opcode counts are identical. Switching dual slab to batch
conversion removes another 14.417941M hardware instructions, virtually exactly
the 14.417920M fewer WARPGROUP.ARRIVE fences. The double partial itself does not
meaningfully reduce work.

Single full unrolling improves paired time by 2.67% despite LOWER issue-active
(54.60 -> 52.62%). This directly falsifies treating a lower issue-active value
as a performance regression by itself. The matched dual slab does regress:
nearly identical instruction work, 9.09% more active cycles, 5.79% slower graph
time, fewer eligible warps (0.82368 -> 0.75827). Different profiling clocks and
timing boundaries mean the cycle and graph ratios need not match exactly.

## Matched stall evidence and next dependency check

Single full / dual slab issue-idle samples: barrier 6,242 / 11,412;
long-scoreboard 15,109 / 22,961; dispatch 848 / 773. The largest dual
long-scoreboard PC is producer 0x20f0, dependent on empty-slot predicate P0
(10,631 samples); consumer ready checks also remain exposed. Added consumer
barrier hotspots are WARPGROUP.DEPBAR.LE gsb0,0x1, e.g. 0xc5d0/0xadc0.

A specific SASS discrepancy needs a controlled follow-up: the slab schedule
emits `gsb0` on every K32 QGMMA, whereas the plain schedule marks only the last
QGMMA in each K128 group. Both then use a hardware wait immediate of 1. The
source calls commit once per K128 group. Do not equate the source-level group
with the actual pending hardware batch without verification. A legal PTX
control can explicitly commit every K32 and wait for at most four pending
groups, retaining an entire current K128 group while scaling the previous one.
This is a hypothesis about effective overlap, not yet a verified fix.

## Interpretation of weight reuse

At fixed 64-wide tile, changing partial buffers does not alter mathematical
weight reuse or load work: QGMMA, FFMA, LDS.128 and TMA counts are identical.
The earlier 96-to-64 tile change is a different comparison (more CTA tasks and
less weight reuse across rows). If "reuse" means physical operand-register
reuse, two live ranges remove that hazard but do not remove barrier predicates,
conversion instruction dependencies, hardware group waits or slot backpressure.
