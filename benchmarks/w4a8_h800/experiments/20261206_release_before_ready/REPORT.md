# Release current slot before next-ready query

Date: 2026-12-06. Status: correct exploratory candidate, no established stable speedup; not promoted.

Split current MMA completion/fencing from scale promotion. Immediately after completion and all current-slot reads, arrival releases the slot. Only then query the next stage, load next operands, and finish scale/promotion. Preserve current scale until all FFMA reads finish. Two source variants place promotion before or after next-data prefetch, while preserving the original stage unrolling and tile.

Continuous-ring correctness requires wait_stage<true> after arrival because arrival advances ring_stage; the ordinary wait_stage call would query one slot too far ahead. The experimental branch is restricted to the measured slab path.

SASS confirms the requested ordering. Prefetch-first: wait0 0x38b0, arrival 0x38c0, next-ready query 0x38d0. Promote-first: wait0 0x3810, arrival 0x3820, query 0x3830. The compiler moves the query ahead of much promotion even in the second source variant. Both retain 16 QGMMAs, four waits, REG=168, zero stack/local memory and unchanged shared allocation.

Five alternating paired blocks: control 1.268105 ms, release/prefetch-first 1.282860 ms, release/promote-first 1.286574 ms. The small first-variant difference is not accepted as a stable gain. Both compare all 83,886,080 values bitwise equal to original Humming and pass sampled FP32 checks. No sanitizer or fresh NCU coverage is claimed at this point. Keep the first source variant available for a later depth interaction test, but do not replace production headers.

The dependency next-ready -> current-slot release is removed. The small timing change does not prove either the producer or memory path has no remaining optimization room; other waits and scalar work still remain.
