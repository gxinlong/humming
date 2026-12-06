# Dual-partial audit: instruction accounting and scheduler stalls

Disposition: diagnostic; retain the committed CTA 96x128x128 eight-stage setting.
Parent: 89c5b578be2918a11044277cf2c873fb496ce7e0. No library source changes.
The retained eight-stage optimization is ad394e76ee6876412c77f548d8bdb61b102a8d72.

## Comparison contract

Compare the frozen single64_s4 and dual64_plain_r10_s4 implementations with the
same CTA 64x128x128, four stages, register usage level 10, vector output, GPU 0,
and original routing fixture. The earlier full-output bitwise and paired timing
evidence is in the preceding 20261206 dual-partial experiment. This step adds
fresh `ncu --set full --clock-control base` captures with source counters and
exclusive GPU checks. NCU replay timing is not CUDA Graph benchmark timing.

## Corrected instruction explanation

The comparison is not solely a partial-buffer change: the single implementation
unrolls four stages in a repeated loop and interleaves each K32 conversion/issue;
the dual plain implementation fully unrolls all 32 groups and converts a whole
K128 group before issue. Double buffering does not mathematically remove GEMMs,
conversion or scale operations.

Hardware executed instructions are 617,498,192 versus 550,925,840 (-10.78%).
Per-PC source counters identify these deterministic differences:

| Opcode | Single | Dual | Dual minus single |
|---|---:|---:|---:|
| UMOV | 30,854,560 | 9,565,600 | -21,288,960 |
| UIADD3 | 32,613,108 | 14,478,068 | -18,135,040 |
| WARPGROUP.ARRIVE | 18,022,400 | 3,604,480 | -14,417,920 |
| R2UR | 171,864 | 6,479,704 | +6,307,840 |
| ULOP3.LUT | 5,632,000 | 2,478,080 | -3,153,920 |
| USHF.R.U32.HI | 3,773,440 | 619,520 | -3,153,920 |

WARPGROUP.ARRIVE is five per K128 group in the single slab path (an initial
fence plus four slab fences), versus one per group in the plain path. The
arithmetic, data and scale work is unchanged: QGMMA 14,417,920; FFMA 115,343,360;
LDS.128 7,542,880; UTMALDG.2D 535,040; UTMALDG.3D 901,120 in both captures.
Both have 3,604,480 WARPGROUP.DEPBAR instructions, with different pending counts.
Per-PC instrumentation and aggregate hardware counters are separate NCU replay
passes: total source-counter sums differ, including data-dependent polling.
Do not present their difference as an exact decomposition of the hardware total.

## Issue-active is an outcome, not a causal explanation

Issued instructions: 617,513,622 -> 550,941,367. Active SMSP cycles summed across
the device: 1,130,951,897 -> 1,160,269,947 (+2.59%). Issue-active is 54.6012% ->
47.4839%. Most of this percentage decline follows from doing fewer issued
instructions in comparable time. A lower issue-active percentage does not by
itself mean extra harmful stalls; fewer address/fence instructions are desirable.
The earlier phrase that issue-active "offset the instruction reduction" was
accounting, not a demonstrated cause.

## Actual stall locations

The two captures contain different sample counts; compare sample distributions,
not additive elapsed cycles. Total dispatch samples increase 9,688 -> 14,781,
mostly FFMA (3,565 -> 11,129), but dispatch samples on cycles where the scheduler
issues nothing decrease 835 -> 513. They cannot explain the added issue-idle
time by themselves. GMMA/warpgroup-arrive samples also decline.

Issue-idle long-scoreboard samples grow 14,945 -> 24,355. The largest new hotspot
is producer PC 0x20f0, the conditional BRA dependent on the P0 returned by
SYNCS.PHASECHK at 0x20e0 while waiting for an empty slot: 2,656 -> 9,063 samples.
The consumer's next-ready branches also contribute, e.g. dual 0x4da0. This is
not evidence that DRAM peak bandwidth is saturated, nor does sampling separate
barrier-query return latency from time spent waiting for data without further
control. Consumer integer conversion LOP3/SHF instructions account for most of
the increased issue-idle math-pipe-throttle samples (total 2,125 -> 5,475).
Issue-idle fixed-latency wait samples increase 9,681 -> 12,975.

Dual SASS demonstrates an additional scheduling coupling: 0x3d00 issues the
last current QGMMA; 0x3d10 waits pending<=1; 0x3d20 releases the old slot;
0x3d30/0x3d40 query/branch for a future stage; only after that do previous-group
scale FFMAs start at 0x3da0. The compiler hoists the future ready query before
the scale work it could otherwise overlap. Independent accumulator registers
are real (e.g. R24..R55 and R56..R87), but that alone does not remove conversion,
predicate, integer-pipeline and producer/consumer ring dependencies.

## Remaining controlled check

Fully unroll the single-partial path while retaining its slab conversion order,
then compare with the existing fully unrolled dual slab path. This separates
unrolling from the intended accumulator-overlap benefit. Inspect actual SASS
and no-spill status before correctness/timing. Do not infer register-bank
conflicts or an intrinsic limit to dual-partial scheduling from these samples.

Metric interpretation: https://docs.nvidia.com/nsight-compute/ProfilingGuide/
Source metrics and hardware aggregates are separate profiling observations.
