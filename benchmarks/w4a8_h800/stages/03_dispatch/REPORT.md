> Historical report, measured on 2026-12-05 and archived on 2026-12-06. Statements about uncommitted code or installation describe that historical point. The current disposition and corrections are in ../../HISTORY.md. External artifact links resolve on slime_dev1 under `/gxl-workspace/humming_dispatch_20261205`.

# Fixed-tile W4A8: dual-group dispatch-stall investigation

Date: 2026-12-05. Host: slime_dev1. Status: the dispatch increase is localized and controlled experimentally; no new candidate beats the installed slab implementation. The 80% Tensor Core / 0.8 ms objective remains unmet.

## Scope and reproducibility

- CTA 96x128x128, warp 96x16x128, four shared-memory stages, one kernel per complete call, one CUDA stream throughout. No routing buckets or tile changes.
- 512 experts, 40960 routed rows, N=2048, K=4096, FP8 E4M3 activation, INT4 weight, BF16 group-128 scales, BF16 output. The fixture SHA256 is `b7a64c0fa8f3b14d560aa0f0d25145f993ce5ebe3c1c92d2ed29873e1dfa2b54`.
- Original Humming revision: `bb9f595d3bcecb6c241536aa0795528ffbfb7410`. The historical 1415.15 us result was reproduced at 1415.9385 us in the preceding run, `../humming_h800_20261205/results/concurrent.json`. Current paired controls account for clock/temperature variation; do not compare isolated runs as if their clocks were identical.
- GPU0 UUID `GPU-0d751894-d656-ec9a-8dbd-6c27da830c5a`; driver reports NVIDIA L20Y, SM90, 132 SMs, 80 GiB class. This is the user-designated H800 development machine.
- `/opt/sglang-cu130`, PyTorch 2.14.1+cu130, NVRTC 12.9, NCU 2025.2.1. No clock or power setting was changed.
- Formal timing is outside NCU: ten warmups, 100 CUDA Graph replays between CUDA events, synchronization after the last event. Seven alternating paired blocks in `results/final_controls.json`.
- Every successfully launched candidate was compared across all 83,886,080 outputs against the immutable original Humming reference. All passed bitwise equality. Small independent FP32 samples also passed.

## Final controlled measurement

| Implementation | Graph latency, us | Tensor activity, % | Issue active | Dispatch stall / issue active |
|---|---:|---:|---:|---:|
| Original Humming | 1441.554 | prior profile 44.11 | prior profile 0.495 | — |
| Installed IMAD + slab | 1328.465 | 50.009 | 0.5133 | 0.5177 |
| Dual-group, non-spilling | 1344.011 | 48.431 | 0.4403 | 0.8917 |
| Same dual CUBIN, wait<1> changed to wait<0> | 1389.502 | 46.735 | 0.4213 | 0.3138 |
| Same dual CUBIN, scale reuse enabled on all FFMA | 1365.490 | 46.899 | 0.4246 | 0.5143 |

Timing: `results/final_controls.json`. NCU: `profile/{slab_current,dual_native,dual_wait0,dual_reuse_all}_control/`. Original NCU values are explicitly from the preceding verified run, not recollected in this round. The four current profiles each have full+PmSampling and source+SourceCounters reports.

The installed version retains a 7.85% latency reduction relative to the original in this paired batch. No candidate from this investigation is installed. NCU timing is not substituted for graph latency.

## The precise FFMA hotspot and its dependencies

PC offsets below are relative to the dual native kernel text, with lineinfo CUBIN SHA256 `3ca3eaaa580cad9c4fbada12d72ad627c5b32c9c4983c3b473402eb6cba3fcf5`.

```sass
0x9410 QGMMA.64x96x32.F32.E4M3.E4M3 R72, R132, gdesc[UR28], R72, gsb0
...
0x9660 FFMA R187, R42, R24, R187
...
0x9c60 QGMMA.64x96x32.F32.E4M3.E4M3 R24, R136, gdesc[UR32], RZ, !UPT
0x9c70 QGMMA.64x96x32.F32.E4M3.E4M3 R24, R140, gdesc[UR36], R24
0x9c80 QGMMA.64x96x32.F32.E4M3.E4M3 R24, R144, gdesc[UR40], R24
0x9c90 QGMMA.64x96x32.F32.E4M3.E4M3 R24, R148, gdesc[UR44], R24, gsb0
0x9ca0 WARPGROUP.DEPBAR.LE gsb0, 0x1
...
0x9e80 PRMT R72, R199, 0x7632, R72
...
0x9ed0 IMAD.U32 R72, R72, 0x10000, RZ
0x9ee0 LDS R199, [R156+0x5000]
0x9ef0 FFMA R179, R74, R72, R179
0x9f00 FFMA R187, R90, R72.reuse, R187
0x9f10 FFMA R180, R75, R72, R180
0x9f20 FFMA R181, R78, R72.reuse, R181
```

The `.reuse` flags were checked with nvdisasm and instruction encoding. `ncu_report.sass_by_pc()` omits them. The encoded high word at 0x9f00 is `080fe200000000bb`; at 0x9ef0 it is `000fc200000000b3`.

For `0x9f00`:

1. R187 is the final FP32 accumulation. Its preceding writer is FFMA at 0x9660, 138 instruction slots earlier. Adjacent FFMA instructions update different final registers.
2. R90 is in the previous group's WGMMA result range R72..R119. The last producing QGMMA is at 0x9410, 175 slots earlier. The wait at 0x9ca0 completes that group while permitting the newer group to remain in flight.
3. R72 is now a BF16-to-FP32 scale, formed by PRMT/IMAD; the final IMAD writer is three instruction slots earlier. Earlier partial values in R72 have already been consumed, so the register is reused for scale conversion.
4. The newer group's QGMMA writes R24..R71. Its accumulator range is disjoint from this FFMA's partial and final inputs.

Thus this is not a chain of immediately dependent FFMA updates to the same accumulator, nor an omitted wait on R90. Dispatch is reported on ready instructions. The short scale-conversion dependency exists, but the dispatch bucket does not establish it as the cause.

The native dual profile gives this PC 38 all-cycle dispatch samples and zero not-issued dispatch samples. The source is `arith/mainloop_arith.cuh:592`. All 1536 static FFMA instructions perform the same 32-group scale promotion work; total dynamic FFMA work is unchanged by dual buffering.

## What caused dispatch to increase, and what is actually established

The dual pipeline overlaps the previous group's 48 FP32 scale-promotion FMAs with the next group's asynchronous WGMMA, keeping two partial fragments plus a final fragment live (144 FP32 registers per math thread, before operands and other state). It changes the simultaneous register-read/write and arithmetic issue demand.

Two controls preserve the native register numbering, arithmetic instruction sequence and launch configuration:

- Replacing only the 31 wait-group thresholds from 1 to 0 reduces the dispatch ratio from 0.8917 to 0.3138, a 64.8% reduction. Latency worsens by 3.38%. Barrier stall / issue active rises from 0.4699 to 1.6614. Serialization removes much of the dispatch contention but exposes more waiting.
- Enabling only the second-source reuse bit on every FFMA reduces dispatch to 0.5143, yet latency worsens by 1.60%. GMMA stall rises from 0.1104 to 0.3548 and misc stall from 0.1533 to 1.1298. Reuse affects where stalls occur; maximizing this hint is not a throughput optimization.

This isolates an overlap- and operand-reuse-sensitive structural dispatch conflict. It is consistent with register-file access/operand-collection pressure, rather than an adjacent-FFMA RAW chain. The exact Hopper bank, read/write port, or collector mechanism is **not** exposed by these measurements. Calling a specific bank conflict proven would overstate the evidence.

NVIDIA defines dispatch stalls as ready instructions held by dispatch conflicts/events, and explains the distinction between all-cycle and not-issued sampling in the [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) and [UI documentation](https://docs.nvidia.com/nsight-compute/NsightCompute/). NVIDIA engineers have documented an RF-bandwidth cause for dispatch stalls on a different GPU in [this discussion](https://forums.developer.nvidia.com/t/what-cause-dispatch-stall-how-to-avoid-it/233021); that is a mechanism hypothesis, not a Hopper-specific proof.

## Why the larger dispatch count is not the main exposed loss

| Source profile | All samples | Dispatch samples | FFMA dispatch samples | Not-issued samples | Not-issued dispatch | Not-issued FFMA dispatch |
|---|---:|---:|---:|---:|---:|---:|
| Slab | 124436 | 10997 | 3239 | 34829 | 1044 | 331 |
| Dual | 129236 | 16911 | 10937 | 44652 | 663 | 276 |
| Dual wait0 | 135453 | 5880 | 2449 | 62428 | 1055 | 491 |
| Dual reuse-all | 134184 | 9580 | 5536 | 59292 | 2577 | 1775 |

The dual FFMA all-cycle dispatch count triples, while its not-issued count does not increase. Native dual dispatch accounts for 1.485% of that profile's not-issued sample pool; FFMA dispatch accounts for 0.618%. These are sample shares, **not percentages of kernel duration**. All-cycle and not-issued samples can come from different replay passes; do not subtract the two pools or infer exact saved cycles.

The larger exposed sampled categories in native dual are long-scoreboard (18415), fixed-latency wait (10134), and barrier (5610). Their precise dependencies include:

```sass
# Producer: cannot reuse a stage until consumers release it.
0x2310 SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR4], R3
0x2320 @!P0 BRA ...
0x2330 BAR.SYNC.DEFER_BLOCKING 0x2, 0x80

# Consumer: next TMA-loaded stage must be ready before LDS.
0x60a0 SYNCS.PHASECHK.TRANS64.TRYWAIT P1, [UR13], R220
# Independent FFMA instructions are already interleaved here.
0x6130 @!P1 BRA ...
0x6140 LDS.128 R136, [R4+UR6+0x8400]

# Tile setup: input scale must arrive before uniform-register use.
0x3850 LDG.E R24, desc[UR36][R24.64]
0x3880 R2UR UR7, R24
```

At 0x2320 there are 9320 not-issued long-scoreboard samples; at 0x6130 there are 448; at 0x3880 there are 818. Producer polling contributes heavily, so aggregate long-scoreboard samples must not be equated with stalled math loads or with DRAM saturation. Barrier phase-check predicate production, conditional branch resolution, and LDS/dequant consumers are distinct dependencies.

## Targeted source experiments

Each row uses its own same-process paired anchor; absolute values across rows are not directly comparable.

| Experiment | Candidate us | Paired slab anchor us | Result |
|---|---:|---:|---|
| Release consumed stage before promotion | 1333.64 | 1325.60 | Same CUBIN as native dual; source order was already rescheduled |
| Defer promotion and interleave conversion/FMA | 1332.83 | 1325.60 | No gain; interleaved and serial source produce identical CUBIN |
| Dual with per-K32 conversion/issue | 1346.27 | 1321.09 | Actual SASS changed, but no gain |
| Deferred promotion plus per-K32 issue | 1354.11 | 1321.09 | No gain |
| Dual loop unroll 1 | 1546.94 | 1321.20 | No spill, worse scheduling/address work |
| Dual loop unroll 2 | 1480.34 | 1321.20 | No spill, no gain |
| Dual loop unroll 4 | 1457.77 | 1321.20 | No spill, no gain |
| FFMA multiplier operand swap, binary control | 1336.54 | 1323.27 | Native dual 1331.99; no gain |
| Remove producer-internal stage sync on all-TMA slab | 1317.76 | 1305.99 | No gain |
| Same producer sync change on dual | 1335.18 | 1305.99 | Native dual 1341.37; small dual improvement, still slower than slab |

Producer sync experiment retains the math-to-producer completion mbarrier and consumer data-ready waits. It removes only producer-to-producer stage synchronization on the guarded full-TMA path, where load thread 0 issues all transfers/expect_tx. The experiment is not installed or accepted as a general library change.

Compiler register-usage levels 1 and 2 retain the non-spilling instruction shape. Levels 4/6/8 create an 88-byte stack and 21 static LDL plus 21 STL instructions, and run around 1.36–1.37 ms. Early timing blocks in that sweep were contaminated by another process and are excluded; no comparative speedup is claimed. Resource evidence is in `analysis/cubin_resources.json`.

The additional swapped-operand/reuse-all binary diagnostic failed its disassembler validation before launch; it was excluded. Original CUBINs were never overwritten. `harness/patch_diagnostic.py` writes separate files and verifies that only the intended fields changed before any launch.

## Remaining limitations and disposition

The current slab profile has Tensor activity 50.009%, DRAM active 55.676%, issue active 0.5133, occupancy 18.75%, and no dynamic local-memory loads/stores. The dual profile has the same occupancy and no spills, yet issue active falls to 0.4403 despite fewer total instructions (464.24M versus 521.91M).

The fixed configuration occupies one CTA/SM, with 256 math threads and 128 producer threads, 116736 bytes shared memory, and dynamic register redistribution. A second CTA cannot hide the remaining latency within this configuration. Dual buffering expands live accumulator/operand state; more aggressive compiler scheduling spills, while serialization loses overlap. Removing the dispatch increase alone has therefore not removed the stage-readiness, conversion, and accumulation dependencies that determine issue availability.

These are measured limitations of the tested implementations, **not a proof that 50% is a hardware ceiling or that 80%/0.8 ms is impossible**. The exact RF submechanism remains unresolved. Further useful work would have to create a demonstrably different SASS schedule/lifetime arrangement that improves not-issued behavior without increasing spills or stage waiting; source reordering alone was insufficient here.

No faster production patch was found in this round. Editable Humming keeps the previously verified two-header IMAD+slab implementation. Header hashes were checked at the end:

- `datatype/dequant_single.cuh`: `a107d41a1e6560315ae2c2b7e9776819db6f4f0ac8808eac2e0aec2c7e8bab0d`
- `mma/wgmma.cuh`: `51ae6c236de93293fd799ab92f68310eee60025177e1d9ab7661e5873b82ac34`

Existing unrelated bucket/config/Python changes were preserved, and no commit was made. This round did not change the installed implementation, so it does not claim new sanitizer coverage for rejected prototypes. The retained version's prior multi-seed, boundary-route, memcheck and synccheck results remain in `../humming_fixedtile_20261205/REPORT.md`.
