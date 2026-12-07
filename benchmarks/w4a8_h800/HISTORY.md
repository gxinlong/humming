# Optimization history and decisions

Measurements: 2026-12-05. Retrospective documentation and versioning: 2026-12-06. Original source: `bb9f595d3bcecb6c241536aa0795528ffbfb7410`.

Each section records the implementation change, observed outcome and decision. Times are complete-call unprofiled graph means unless explicitly labeled otherwise. Different experiments have different fresh controls; percentages must be computed within a paired batch. The stage reports, raw results and candidate/source indexes preserve the finer configuration variants.

## 01. Reproduce the baseline, then investigate padding

[Full report](stages/01_baseline_buckets/REPORT.md) · [candidate index](stages/01_baseline_buckets/candidate_index.json) · [source snapshots](stages/01_baseline_buckets/source_overlays.json)

Baseline alignment used the supplied routing and input construction. The original wheel measured 1.43826 ms and original editable checkout 1.44335 ms with bitwise-identical outputs. A later original-source run measured **1.41594 ms**, reproducing the historical 1.41515 ms. Its file is `results/concurrent.json`; 1.41594 is the initial standalone mean, not that file's alternating paired mean.

The selected historical structural change adds inclusive `expert_min_tokens` / `expert_max_tokens` filtering to both grouped scheduler traversal paths, with default bounds that leave ordinary dispatch unchanged. `humming_gemm_bucketed` validates a complete, non-overlapping partition, requires preallocated grouped-contiguous output, and supports sequential calls or caller-owned streams with a join. Original GPU offsets are retained and output regions are disjoint.

Six buckets cover 1-32 / 33-48 / 49-64 / 65-96 / 97-128 / 129+ rows, using M=32/48/64/96/128/176; the first four use N=256 and the last two N=128. Padded rows fall from 63456 to 49920, a 21.33% reduction, while real rows remain 40960. In `results/final_installed.json`, original / serial buckets / concurrent buckets measure **1.429839 / 1.165256 / 1.156103 ms**. Whole concurrent-graph NCU gives Tensor 40.06% and DRAM 57.54%; the improvement removes work rather than fixing the fixed-tile issue bottleneck.

The implementation is retained as an opt-in historical API and committed separately. **It is excluded from all subsequent fixed-tile claims and is not the current recommended optimization path**, following the user's constraint against tile changes and extra streams. Multiple seeds, empty/boundary routes, full bitwise output comparisons and sanitizers passed for the selected bucket policy.

| Attempt | Change and observed effect | Decision |
|---|---|---|
| Tile/stage sweep | Tune CTA shape and stage count; best about 1.404 ms | Insufficient alone; outside later fixed-tile scope |
| Next-group conversion | Convert next INT4 fragment while current WGMMA runs; about 1.435 ms | No useful gain |
| Dual partials in a loop | Keep two group accumulators; about 1.670 ms, compiler serializes waits | Rejected |
| Fully unrolled dual partials | Retains wait_group 1; best about 1.392 ms but 2,749,760 local loads and 281,280 local stores | Rejected spills |
| Producer-side conversion | Move INT4 conversion into producer; after fixing a lifetime bug, correct but over 2.4 ms | Rejected |
| Earlier slot release | Move consumer release earlier; about 1.397 ms | No stable material gain |
| Ordinary MMA / no warp specialization | Replace WGMMA or remove specialized producer; about 3.181 / 1.420 ms | Rejected |
| Intra-CTA K partition | Split K work across roles; best retest 1.469 ms and rare BF16 rounding changes, relative RMSE about 1.87e-5 | Rejected |
| Five / six / hybrid buckets | Reduce padding in successive policies; about 1.28 / 1.21 / 1.15-1.16 ms | Historical opt-in only |
| Grid, raster, extra stages, Stream-K | Additional configuration sweeps | No improvement over selected bucket policy |

## 02. Fixed tile: reduce conversion instructions and start MMA sooner

[Full report](stages/02_fixed_tile/REPORT.md) · [candidate index](stages/02_fixed_tile/candidate_index.json) · [source snapshots](stages/02_fixed_tile/source_overlays.json)

From this point the retained implementation keeps CTA **96x128x128**, warp **96x16x128**, four stages, one CTA/SM, one kernel and one stream. K32 below is the existing WGMMA instruction granularity; the tile and scale group remain K128.

### Packed IMAD conversion — retained

In `datatype/dequant_single.cuh`, replace the normalized UInt4-to-FP8 bit mapping with packed integer arithmetic for the no-zero-point 4-bit to 8-bit case:

```text
low  = val & 0x0f0f0f0f
sign = (val >> 3) & 0x01010101
result = mad.lo.u32(sign, 121, low)
```

Each byte maps n=0..7 to n and n=8..15 to n+121. The largest result is 136, so no carry crosses bytes. This preserves FP8 bits and scale semantics; the general paths remain unchanged. Isolated paired means in `results/compiler_imad.json` are **1.449044 -> 1.352490 ms**, a 6.66% reduction. This is the isolated conversion effect, not the entire final combined gain.

### K32 conversion/issue interleaving — retained

In `mma/wgmma.cuh`, `transform_b_range` and a guarded `kSlabPipeline` path convert one existing K32 operand, fence and issue its WGMMA, then convert/issue the next operand. Previously all four operands were converted before the first MMA. The existing group completion and scale-promotion order remain, and register operands stay live through the wait. The guard targets the measured packed-K, group-128, no-zero-point W4A8 case and excludes SS, ldmatrix and fused-E8M0 paths.

Within `results/combined2.json`, original / IMAD / IMAD+slab measure **1.439175 / 1.360404 / 1.332531 ms**: an incremental 2.05% reduction over IMAD in that batch. Nine final paired blocks in `results/final_clean.json` give **1.435392 -> 1.319515 ms** (-8.07%). The separate installed-package check in `results/installed_clean.json` gives **1.432431 -> 1.308768 ms** (-8.63%).

NCU Tensor activity improves **44.1128% -> 50.1640%**, DRAM **50.0941% -> 55.8513%**, issue-active **49.5133% -> 51.3391%**, and eligible warps **0.7664 -> 0.8047**. Executed warp instructions fall **573.2755M -> 521.9097M**. QGMMA count stays 10,829,824 and FFMA count 129,957,888, confirming unchanged arithmetic/padding work. Launch registers, shared memory and occupancy remain unchanged; no dynamic spill loads/stores are observed.

Three seeds, 512-expert empty/boundary routing through size 257, full bitwise comparisons, memcheck and synccheck passed. Repository-wide dtype/architecture tests were not run. Some exploratory runs were rejected for GPU contention; in particular `combined.json`, `stages.json`, `final.json` and `installed_final.json` are not accepted performance evidence.

| Attempt | Implementation change and effect | Decision |
|---|---|---|
| Dual partials | Maintain two group accumulators; default allocation spills | Rejected |
| Dual partials, register-usage 0 | Real wait_group 1 and no spill; about 1.342 vs 1.333 ms, issue falls to 44.09%, Tensor 48.57% | Rejected; investigate dispatch next |
| Delayed epilogue preparation | Move address/state work later | No stable benefit or spill fix |
| Producer registers 40 -> 24 | Give consumer more registers | No baseline improvement |
| NVRTC 13.0 | Change compiler from native 12.9 | Correct but no stable substantial gain |
| Write-only first MMA destination | Change inline-PTX output constraints | Up to 200-byte stack; rejected |
| Stage counts 3 / 5 / 6 | Change ring depth, keep tile | 1.498 / 1.395 / 1.390 vs four-stage 1.328 ms; retain four |
| Consumer unroll 1 / 2 | Reduce loop unrolling | 1.488 / 1.436 ms; rejected |
| Producer unroll 4 | Unroll submissions | 1.320 vs 1.328 ms in one run; not stable |
| Remove initial fence / issue in two-slab batches | Adjust operand preparation fences and scheduling | 1.328 / 1.331 vs 1.317 ms; rejected |
| One active producer warp | Reduce participating producer threads | About 1.389 ms; rejected |

## 03. Dual-group dispatch stalls: isolate SASS effects

[Full report](stages/03_dispatch/REPORT.md) · [candidate index](stages/03_dispatch/candidate_index.json) · [source snapshots](stages/03_dispatch/source_overlays.json)

No production change was retained. `results/final_controls.json` compares original **1.441554 ms**, retained slab **1.328465 ms**, dual native **1.344011 ms**, a same-binary wait1-to-wait0 control **1.389502 ms**, and an all-reuse-bit control **1.365490 ms**. The binary controls reduce dispatch samples but lose performance. They do not prove that one specific register-bank mechanism caused the original increase.

The FFMA dependency audit distinguishes R187's prior writer 138 instructions earlier, R90's completed previous partial, and R72's newly loaded scale three instructions earlier; the new MMA writes a disjoint R24..R71 set. Dual-pipeline FFMA dispatch *all-sample* counts increase substantially without the same increase in not-issued samples. Those counts cannot be interpreted as an additive cycle breakdown or a percentage of kernel wall time.

| Attempt | Change and observed effect | Decision |
|---|---|---|
| wait_group 1 -> 0 binary control | Stronger serialization; normalized dispatch falls but graph time rises | Diagnostic only; reject |
| Maximize operand reuse bits | Patch reuse hints in the same binary; dispatch falls but graph time rises | Diagnostic only; reject |
| Early release / deferred promotion reorder | Move source statements; resulting CUBIN is identical | No actual machine-code change |
| Dual K32 interleaving / deferred promotion | Adjust two-partial scheduling; 1.34627 / 1.35411 vs 1.32109 ms | Rejected |
| Dual consumer unroll 1 / 2 / 4 | Change loop form; 1.54694 / 1.48034 / 1.45777 vs 1.32120 ms | Rejected |
| Swap FFMA operands | Perturb register assignment; 1.33654 vs native dual 1.33199 and slab 1.32327 ms | Rejected |
| Remove internal producer synchronization | Keep completion/data-ready barriers, remove a guarded producer-to-producer sync; slab 1.31776 vs 1.30599 ms, dual 1.33518 vs 1.34137 ms | No gain over retained slab |
| Register-usage levels | Levels 4/6/8 introduce an 88-byte spill stack; 1/2 avoid spill | No winning candidate |

SASS offsets and register identities apply only to the archived binary hash. Same-source-looking code and lower stall counters are insufficient promotion criteria; the complete-call paired timing remains decisive.

## 04. Move conversion, scale and ownership to improve overlap

[Full report](stages/04_overlap/REPORT.md) · [candidate index](stages/04_overlap/candidate_index.json) · [source snapshots](stages/04_overlap/source_overlays.json)

The objective was relaxed to **80% DRAM OR Tensor activity**, with tile and single-stream constraints retained. No new implementation consistently beat the installed 1.31-1.33 ms path. Every comparator below is the same-run retained implementation.

| Attempt | What changed | Candidate / comparator ms and outcome |
|---|---|---|
| Early release | Release after MMA completion before promotion | 1.3270 / 1.3080; reject |
| Raw prefetch before release | Prefetch next raw fragment, release before promotion | 1.3177 / 1.3080; reject |
| Producer conversion, 128 / 256 threads | Producer expands INT4 to FP8 | 1.6189 / 1.3164; 1.5639 / 1.3263; reject |
| Producer conversion with SS MMA | Write expanded operand to shared memory | 1.6973 / 1.3082; reject |
| Three roles, RS / SS | Separate TMA producer, converter and math roles | 1.4413 / 1.3205; 1.6047 / 1.3205; reject |
| Faster converter scheduler | Simplify scheduling, four-stage unroll, 32 converter registers | 1.4402 / 1.3042; reject |
| SS dual partials | Two partials with ordered promotion | 1.6426 / 1.3042; spill, reject |
| Two CTAs/SM, three stages | Higher occupancy; disable split issue to compile | 4.5768 / 1.3052; 224-264-byte stack and LDL/STL, reject |
| Warp / warpgroup release arrival | Reduce arrival participants with matching counts | 1.3210 / 1.3133; 1.3244 / 1.3133; reject |
| Suspend hint 32 / 0 | Shorten mbarrier wait hint | 1.3196 / 1.3133; 1.3251 / 1.3133; reject |
| Scale-first / weight-first TMA | Reorder three transfers | 1.3145 / 1.3196; 1.3206 / 1.3196; no stable gain |
| cp.async scale / activation | Replace selected transfer path | 1.3184 / 1.3196; 1.3384 / 1.3196; no accepted gain |
| Early scale conversion, single / dual | Prepare BF16 scale before wait | 1.3449 / 1.3177; 1.3302 / 1.3177; reject |
| Independent raw reuse, RS / SS | Decouple raw INT4 slots from expanded FP8 slots | 1.5851 / 1.3299; 1.6933 / 1.3299; reject |
| Conservative double-B registers | Preserve operand lifetime while prefetching | 1.4639 / 1.3223; 1.4718 / 1.3223; reject |
| Aggressive RS early release | Release expanded slot immediately after loads, with later sync variants | Sparse wrong answers (1540 violations; another synced variant 178); not a validated protocol |

Producer conversion, three-role RS and decoupled RS report Tensor/DRAM activity of **37.00/41.07%, 44.65/49.82%, 40.12/45.40%** respectively. The latter paths increase shared memory from 116736 to about 183296-184320 bytes and add LSU traffic and handoff barriers. Some have more eligible warps but lower Tensor activity: moving conversion off the math role does not make the whole dependency path cheaper.

Numerical ablations remove conversion, scale promotion, or both: about **1.2305 / 1.2382 / 1.1411 ms** against 1.3196 ms. Tensor/DRAM activity reaches at most **58.18/64.82%** in the remove-both case. These change the required computation and are **diagnostic only**, neither valid optimizations nor a proven performance lower bound.

## 05. Sparse stage timing, SASS critical path and output-path optimization

[Full report](stages/05_stage_timing/REPORT.md) · [candidate index](stages/05_stage_timing/candidate_index.json) · [source snapshots](stages/05_stage_timing/source_overlays.json)

### Vector output — retained as an explicit configuration

Set **`use_tma_c=false`**, retaining input TMA and the installed IMAD+slab headers. This selects the existing coalesced shared-to-vector-global output path and removes output tensor-map updates/fences and output-TMA control overhead. It does not alter the input pipeline, tile, scale group, padding or stream count.

| Paired result | Original ms | IMAD+slab with TMA output ms | Vector output ms |
|---|---:|---:|---:|
| `results/final_clean_1.json` | 1.436037 | 1.305374 | **1.265989** |
| Independent `results/prefetch_final_1.json` | 1.428542 | 1.308498 | **1.270562** |

Incremental time reduction is **3.02% / 2.90%**, or **11.84% / 11.06%** versus each fresh original control. NCU Tensor activity improves **50.349% -> 52.665%**, DRAM **56.089% -> 58.481%**, issue-active **0.51325 -> 0.54080**, eligible warps **0.80463 -> 0.85727**. Whole-kernel amortized stage-equivalent cycles fall **762.676 -> 729.141**. Full bitwise outputs, extra seeds, boundary routing and memcheck/synccheck passed. The default library setting was not changed.

### What the cycle probes establish

Predicated `%clock` reads sample 9 of 132 CTAs, one lane of each 128-thread role, tile ordinals 16/32/48/64 and inner stages 4..27. Two adjacent timestamps cost about 3 cycles. Depending on the probe, observer overhead is 0-6.5%; the seven-timestamp joint probe costs 11.74% and is excluded from native quantitative attribution. No probe spills were observed.

| Sampled consumer interval | Cycles | Interpretation |
|---|---:|---|
| Convert and issue four K32 MMAs | 353-362 | Software issue window, overlapping asynchronous execution |
| Next-stage TMA-ready query/wait | 107-113 | Query/predicate cost plus possible data-not-ready delay; not a pure DMA latency measurement |
| Two raw LDS issues | 10-16 | Issue interval, not completion latency |
| Residual wait_group 0 | 35-55 | Remaining software wait after ready-query/raw-prefetch work |
| Scale promotion, 48 FFMAs | 148-150 | Instruction window; can overlap another math warpgroup and producer refill |
| First QGMMA to completion-wait return | 436-492 | Includes later issue and intervening software; not intrinsic MMA latency |
| Last QGMMA to completion-wait return | 179-228 | Includes intervening work and wait overhead |
| Completion-wait return to next first QGMMA | 223-235 | Per-warpgroup gap, partly covered by the other warpgroup |

Separately, producer free-slot query/wait averages **187.2 cycles** (median 78.5), and addressing/elections/submission of A+B+scale plus expect-tx averages **399.3 cycles**. The latter is submission cost, not transfer completion. Producer and consumer intervals overlap and must not be added.

Interior stage period is roughly **685-690 cycles**. The whole-tile plus scheduler probe gives `(24094.6 + 511.8) / 32 = 768.95 cycles/stage`; boundary windows suggest roughly 80-100 amortized cycles. Separate probes perturb scheduling differently, so these are not an exact 768-cycle waterfall. The two math groups' sampled gaps overlap for 13.525% of their perturbed observed interval; that is not a whole-GPU idle percentage.

Corrected SASS order in the retained capture:

```text
Math group A: convert/issue current four QGMMAs
              | current asynchronous MMA execution -----------------|
              next-ready query -> raw LDS -> residual wait_group 0
              next-scale LDS -> slot-release arrival -> most FFMAs
                                             next conversion -> next QGMMA
Math group B:       staggered version of the same sequence; covers part of A's gap
Producer:     wait for ALL required release arrivals -> address/elect/submit TMA
              | transfers overlap math and scalar work where dependencies allow |
```

In that binary, next-scale LDS is at **0x3c50**, release arrival **0x3c60**, next conversion **0x3de0**, last current FFMA **0x4050**, and next QGMMA **0x40d0**. Thus release need not wait for every FFMA; earlier source-order explanations that serialized all promotion before release were too strong. Reuse still requires all participating consumers' arrivals. The producer's 0x2210 query / 0x2220 branch waits for consumer release, not directly on raw HBM data. Source-counter samples are correlated instruction observations, not additive cycle ownership.

The 107-113-cycle ready interval has no matched already-ready calibration. It therefore does not prove that data was unavailable for that entire period, that DRAM is bandwidth-bound, or that submission optimization is exhausted. If sustained genuine ready starvation is established, effective supply is below potential demand; identifying the cause still requires release, submission and completion timing.

### Other fixed-tile experiments

| Attempt | Change and observed effect | Decision |
|---|---|---|
| Serialize wait before ready-query | Force current MMA completion before querying next data; about 1.326 vs 1.320 ms | Neutral; compiler changes prevent exact overlap subtraction |
| Explicit TMA election | Explicit leaders for transfer issue; about 1.406 vs 1.320 ms, unroll4 about 1.395 ms | Rejected |
| One producer warp, same resources | Keep launch/register budget but reduce active producer lanes; 1.355 / 1.369 vs 1.295 ms | Rejected |
| Convert all slabs before burst | Change scheduling to a conversion batch; 1.3058 vs 1.3092 ms | No stable gain |
| Ordered math groups / phase delay | Alternate group issue or delay by 128/256 cycles; 1.366 / 1.3353 / 1.3201 vs 1.3092 ms | Rejected |
| Bulk scale copy | Replace 256-byte scale transfer; TMA-output variants 1.3145/1.3051 vs 1.295 ms; vector-output variants 1.2714/1.2537 ms in one batch | No isolated repeatable gain over vector output |
| Direct register output | Bypass shared-memory coalescing; correct, about 1.307 vs 1.266 ms | Rejected |
| Prefetch 1 / 2 / 4 converted B slabs | Separate next-B registers; first batch 1.246907 / 1.281513 / 1.300008 vs 1.273655 ms | One-slab apparent gain requires independent retest |
| Independent one-slab retest | Same idea with vector output: 1.273172 vs 1.270562 ms; with TMA output 1.376964 vs 1.308498 ms | Rejected unstable gain; ordinary compiler also sinks conversions after wait |
| Forced preconversion dependency | Force earlier conversion through inline dependencies; 1.451564 vs 1.260957 ms | Rejected; new operand-lifetime waits |

For forced preconversion, SASS changes from four waits for 16 QGMMAs to **16 wait-zero instructions**. Example: QGMMA at **0x3390** reads R72..R75, wait0 at **0x33f0** protects a SHF write to R72 at **0x3400**. Register reuse, rather than spills, introduces serialization. Tensor/DRAM activity falls to **42.10/47.28%**. This explains the measured candidate's regression; it does not prove that an ideal early-conversion schedule would regress. Ordinary one-slab prefetch passed extra seeds, boundary routing and sanitizers but still failed the performance-selection criterion; the forced version only has full original-fixture correctness coverage.

### Pipeline warmup clarification, checked on 2026-12-06

The input pipeline is a true four-slot ring. The producer prologue submits stages 0, 1 and 2; its first mainloop iteration submits stage 3. The consumer may start when stage 0 is ready: there is no gate requiring all four slots to have completed first. Each physical slot for stage j is reused after stage j-4's consumers release it. Producer work includes the free-slot wait, a 128-thread synchronization, addressing, three leader elections, A/B/scale submissions, expect-tx and state advance. The ten graph warmups are separate from this per-kernel prologue.

Four slots provide lead distance; they do not guarantee four ready buffers throughout steady state or prove that the producer issue path has no optimization space. No new optimization or performance result is claimed for this source-level clarification.

## Current decision and remaining work

Keep the IMAD+K32-interleaved implementation and explicitly select vector output for this measured workload. Keep rejected implementations isolated as historical patches; do not silently enable them. Continue fixed-tile, single-stream experiments with one change per version and fresh paired controls.

The evidence supports software dependencies, operand lifetimes, scalar work and buffer ownership as remaining constraints. It **does not establish that 80% is impossible**. Next investigations must distinguish real not-ready time from barrier-query overhead, and align producer release/submission/completion with both math groups without creating enough instrumentation overhead to change the behavior being measured.

## 2026-12-06 follow-up: wait-bound B lifetime

The [first new attempt](experiments/20261206_wait_operand_lifetime/REPORT.md) binds current B operands to the wait asm, with and without a next-conversion predicate and at two allocator levels. All four variants retain 16 static WARPGROUP.DEPBAR instructions versus 4 in the control. They are rejected at the requested SASS gate; no new correctness, timing or utilization result is claimed. Production remains unchanged and the other requested lifetime, release and delayed-scale investigations remain pending.

## 2026-12-06 completed follow-up

The [five-attempt follow-up](FOLLOWUP_20261206.md) tests actual B lifetime, early scale prefetch, release before next-ready, no-spill 64-wide dual partials, and stage depth to shared-memory capacity. The newly retained explicit configuration uses eight stages on the original 96x128x128 tile, measuring about 1.245 ms with Tensor/DRAM activity 54.76%/62.04%. The other attempts are documented with their limitations; the 80% / 0.8 ms target remains unmet.

## 2026-12-06 dual-partial causal audit

The [controlled audit](DUAL_PARTIAL_AUDIT_20261206.md) corrects the earlier instruction/issue explanation: 78.17% of the instruction reduction came from full unrolling, and nearly all the rest from fewer fences. Matching these factors removes the alleged intrinsic instruction benefit of two partials. Explicit K32 grouping recovers lost overlap; an exact-binary wait4/wait1 control shows 1.408017 versus 1.438941 ms at identical instruction count. The source fix passes fresh seeds, boundary routing and sanitizers, remains isolated, and does not replace the faster 96-wide eight-stage recommendation.

## 2026-12-07: accepted fixed-stride multi-BM kernel

The user reopened tile selection with BM32/48/64/80/96, BN256/BK128 and six stages. The [new implementation and evidence](experiments/20261207_fixed_stride_multibm/REPORT.md) retain the original fixed-stride scheduler and continuous ring across BM changes. Consumer unroll=1 removes the expanded-loop instruction-supply regression. Final installed 128-CTA calls measure 1.109932 and 1.116701 ms, with bitwise output, dynamic/boundary routes and memcheck/racecheck/synccheck passing. The path is opt-in; no global heuristic change or push is included.
