# Direct ping-pong B and early independent scale prefetch

Date: 2026-12-06. Status: rejected. Fixed CTA 96x128x128, four stages, vector output and one stream.

Use compile-time alternating B buffers directly in MMA instead of copying a prefetched slab back to the original buffer. Load next raw B and BF16 scale into independent register arrays before current completion; preserve current scale until its last use. A two-step loop avoids dynamic register-array indexing. Release follows completion and precedes source-level promotion, but next-ready waiting still precedes release in this first attempt.

SASS: ordinary variant has 16 QGMMA and 4 WARPGROUP.DEPBAR, zero stack/local bytes, 168 launch registers and 115712 dynamic shared bytes (plus 1024 driver bytes). Next scale LDS is at 0x37a0 before wait0 at 0x37c0. However next conversion is still sunk after wait: SHF at 0x39a0 reuses R24 after its old partial was consumed, with final converted B placed in R88..R91. Independent final B storage alone does not constrain conversion temporaries. The forced-predicate variant has 16 waits and is rejected before execution.

Full original-fixture output is bitwise identical for the ordinary candidate (83,886,080 elements); sampled FP32 checks also pass. Five alternating paired blocks give control 1.274360 ms and candidate 1.367486 ms, a 7.31% regression. Raw arrays and telemetry are in results/pingpong_b_paired.json. No new NCU/sanitizer result is claimed and no source is promoted. This is not evidence that a correctly allocated overlapping conversion would regress.

The next attempt will test an actual post-completion use of all current B operands, because empty/tied compiler constraints did not enforce physical lifetime. The cost of that constraint must be included in timing.
