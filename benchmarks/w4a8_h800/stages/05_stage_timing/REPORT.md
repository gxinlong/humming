> Historical report, measured on 2026-12-05 and archived on 2026-12-06. Statements about uncommitted code or installation describe that historical point. The current disposition and corrections are in ../../HISTORY.md. External artifact links resolve on slime_dev1 under `/gxl-workspace/humming_stage_20261205`.

# Fixed-tile W4A8: stage timing, overlap and targeted experiments

Date: 2026-12-05. Host: slime_dev1. The accepted change is an explicit `use_tma_c: false` tuning configuration, retaining input TMA and the installed IMAD + K32 slab kernel. It consistently reduces graph time to approximately **1.27 ms**. The **80% DRAM / 80% Tensor Core / 0.8 ms target is not achieved**. No hardware impossibility or utilization ceiling has been established.

## Controlled outcome

All measurements keep CTA **96x128x128**, warp **96x16x128**, four stages, one CTA/SM, 384 threads, original routing/padding and one CUDA stream. Input is 40960 routed rows over 512 experts, N=2048, K=4096, FP8 activations, INT4 weights, BF16 group-128 scales and BF16 output. Weight conversion remains inside the timed main kernel.

| Same-process seven-block comparison | Original Humming | Retained IMAD + slab | Retained + ordinary vector output |
|---|---:|---:|---:|
| `results/final_clean_1.json` | 1.436037 ms | 1.305374 ms | **1.265989 ms** |
| Independent `results/prefetch_final_1.json` | 1.428542 ms | 1.308498 ms | **1.270562 ms** |

The output-path change improves on the retained implementation by **3.02% / 2.90%**, and on the original in these two batches by **11.84% / 11.06%**. Historical 1.41515 ms was reproduced as 1.41594 ms in the earlier baseline-alignment run; it is not substituted for the fresh paired control. Each block uses 10 warmups and 100 graph replays between CUDA events, with final synchronization; order alternates across blocks. Profiling is separate. Clocks are not manually locked in graph benchmarks; full arrays and telemetry are preserved.

| Separate NCU full/source captures | Tensor activity | DRAM activity | Issue active / cycle | Eligible warps / scheduler | SM cycles / stage equivalent |
|---|---:|---:|---:|---:|---:|
| Retained | 50.349% | 56.089% | 0.51325 | 0.80463 | 762.676 |
| Ordinary vector output | **52.665%** | **58.481%** | **0.54080** | **0.85727** | 729.141 |
| One-slab B preconversion + vector output, rejected as unstable | 52.861% | 58.414% | 0.55066 | 0.84961 | 726.430 |
| Forced preconversion dependency, rejected | 42.100% | 47.283% | 0.46581 | 0.61226 | 912.113 |

Stage-equivalent time is `sm__cycles_elapsed.avg * 132 / 338432`; it includes all kernel work. Tensor is `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`; DRAM is `dram__cycles_active.avg.pct_of_peak_sustained_elapsed`. These are whole-kernel metrics, not useful-row-only GEMM efficiency. All four profiles have 168 launch registers/thread, 18.75% occupancy, and zero dynamic local loads/stores. The first two use 116736 bytes shared memory/CTA. NCU runs at roughly 1.4 GHz; unprofiled graph runs typically reach roughly 1.9 GHz. NCU elapsed time must not replace graph timing.

## What the approximately 768 cycles mean

The preceding retained profile normalized the entire kernel to **767.865 SM cycles per CTA K128 stage**. It was not a measured inner-loop iteration. This round's fresh retained full profile gives 762.676 cycles, consistent within measurement variation.

A full stage has 3,145,728 dense FP8 operations. The counter-derived peak of 8192 operations/SM-cycle gives **384 ideal Tensor Core service cycles**, not the latency of a warpgroup's four asynchronous QGMMAs. In the prior profile, all DRAM reads/writes normalized to one stage require approximately **427.5 ideal bandwidth-service cycles**. Neither number is an individual request-completion latency. At unchanged work/traffic/clocks, 80% corresponds to 480 cycles for Tensor or about 534 cycles for DRAM.

Two-clock steady-loop probes give approximately **685–690 cycles between stage starts**. Separate per-tile probes give:

| Sampled software interval | WG0 mean cycles / tile | WG1 mean cycles / tile |
|---|---:|---:|
| Prologue: zero/setup, output-map update, first ready/load | 1542 | 1678 |
| Epilogue/output | 974 | 1022 |
| Scheduler | 556 | 467 |
| Whole tile, excluding scheduler | 24093 | 24096 |

The independently sampled whole-tile plus scheduler budget is approximately `(24094.6 + 511.8)/32 = 768.95 cycles/stage`. The separate boundary windows total approximately 97.5 cycles/stage. They support a substantial **roughly 80–100 cycle amortized boundary contribution**, but are not an exact simultaneous partition: different probes change scheduling and have different observer overhead. Subtracting all their means to manufacture an exact 768-cycle waterfall would be invalid.

## Instrumentation and perturbation audit

`harness/make_probe.py` adds predicated `%clock` reads and logs to the otherwise-unused stream-K lock pointer. Only CTAs 0,16,...,128, lane 0 of each 128-thread role, and local tile ordinals 16/32/48/64 log data. Stage statistics use K stages 4..27. The sampled math pool is 864 intervals per warpgroup in each one-replay NCU capture. Timestamp arithmetic is unsigned 32-bit.

Every ordinary single-window variant has only two clock reads per sampled interval, with no global store between them. Empty pairs average **2.99 / 3.42 cycles**. There is no register-count increase or spill. However, predication/address code and changed compiler scheduling affect unsampled CTAs too. Sparse sampling does not eliminate that observer effect.

Minimal NCU captures collect only elapsed cycles and cycle frequency, at `--clock-control base`; they do not collect patched source counters during timestamp measurement. Relative to their retained control, individual window binaries change total cycles by approximately 0–6.5%; the MMA-gap probe changes them by about 6.0%. A seven-marker consumer joint trace changes total cycles by **11.74%**, so it is **excluded as a quantitative decomposition of the original binary**. It remains archived as a perturbed dependency-order diagnostic. The joint trace's windows must not be sold as native exposed cycles.

`analysis/probe_sass_audit.json` and each profile's SASS verify the boundaries. In particular, the MMA-wait window brackets exactly `WARPGROUP.DEPBAR.LE 0`; the scale window contains 48 FFMA plus scale preparation; the conversion/issue window contains four QGMMAs and their operand conversion. `cuobjdump` reports only 1024 bytes static shared storage; the launch additionally allocates dynamic storage, producing the 116736-byte total above.

## Stage measurements and what is actually exposed

| Window, separate probe binaries | WG0 mean cycles | WG1 mean cycles | Interpretation |
|---|---:|---:|---|
| Convert + issue four K32 MMAs | 362.0 | 353.1 | Includes ongoing MMA execution; not pure conversion overhead |
| Next TMA-ready query/wait | 112.6 | 107.5 | Predicate-query and possible not-ready delay; not all HBM wait or Tensor idle |
| Issue two raw `LDS.128` | 16.4 | 9.6 | Measures instruction issue; **not** data-ready latency |
| Remaining `wait_group 0` after ready query and raw prefetch | 54.7 | 35.3 | Exposed consumer completion wait; Tensor can still be working |
| Scale preparation + 48 accumulation FFMA | 149.6 | 148.3 | Isolated software window; native code interleaves other work |
| Slot-release arrival | 14.6 | 13.9 | Arrival instruction interval; not producer acquisition time |
| First QGMMA vicinity through completion-wait return | 492.4 | 435.9 | Contains later conversion/issue and ready-query work; not Tensor busy duration |
| Last QGMMA vicinity through completion-wait return | 228.3 | 179.2 | Contains ready wait/raw prefetch, not pure MMA hardware latency |
| Completion-wait return to next first-QGMMA vicinity | 223.4 | 235.5 | Observed no-outstanding-MMA gap for one consumer warpgroup |

Producer probes separately measure **187.2 cycles mean** waiting/querying for a free slot (median 78.5, with a long tail), and **399.3 cycles mean** for the A+B+scale TMA submission sequence. The latter includes addressing, three leader elections, divergence/reconvergence and expect-tx; it is **not** TMA transfer completion time. These producer intervals run concurrently with consumers and cannot be added to their windows.

For the MMA-gap probe, the start is immediately after `WARPGROUP.DEPBAR.LE 0`; the end is seven instruction slots before the next first QGMMA. An example is start at 0x3c90 after wait at 0x3c80, end at 0x4150 before first QGMMA at 0x41c0. The measured interval contains scale promotion, next-fragment conversion, control and trace bookkeeping. It excludes the final seven instruction slots before issue, and does not detect idle time that begins before the completion wait returns.

Taking the interval intersection between the two sampled math warpgroups, within a common middle-of-tile observation window, gives **13.525%** weighted simultaneous observed gaps. This is a diagnostic for the instrumented sampled CTAs. It is **not an exact whole-GPU Tensor-idle fraction**, nor does the complementary 86.475% imply the Tensor pipeline is busy. An outstanding group may still be underfed, queued, finished before software observes completion, or between active tensor operations.

Thus a large part of a single warpgroup's approximately 230-cycle gap is already covered by its neighbor. The 107–113-cycle TMA-ready interval is also scheduled while current MMA is outstanding, but these probes do **not** uniquely measure how much of that interval precedes versus follows actual hardware MMA completion. The defensible exposed quantity is the residual 35–55-cycle software completion wait, together with the sampled no-outstanding-MMA windows—not a fabricated exact “TMA hidden X, exposed Y” split.

## Native SASS critical dependencies

The retained uninstrumented schedule remains:

```sass
0x3b40 QGMMA ... R24, R84, ...        # final current-group MMA
0x3b50 SYNCS.PHASECHK ... P1          # next stage ready
0x3b60 @!P1 BRA ...                  # depends on query predicate
0x3b70 LDS.128 R4, ...               # next packed weight
0x3b80 IMAD.U32 R152,R93,0x10000,RZ   # current scale prep
0x3b90 PRMT R93,...
0x3bb0 LDS.128 R8, ...
0x3bc0 WARPGROUP.DEPBAR.LE gsb0,0
0x3be0 FFMA R141,R24,R152,R141        # consume current partial
0x3c50 LDS R153,...                  # next scale, separate register
0x3c60 SYNCS.ARRIVE ...              # current-slot release arrival
... current scale FFMAs continue ...
0x3de0 SHF ... R4                    # next conversion begins
... conversion interleaved with promotion ...
0x4050 FFMA ... R71,...              # last current-partial use
0x40d0 QGMMA ... R24,R72,...          # next first MMA overwrites partials
```

There are two coupled paths:

1. `TMA ready -> predicate -> conditional branch -> LDS -> SHF/LOP3/IMAD -> next B operands -> QGMMA`.
2. `current QGMMA -> wait0 -> current partial reads by 48 FFMA -> safe partial-register reuse -> next QGMMA`.

The next scale is loaded into R153 while current FFMAs use R152/R93. Release arrival precedes most FFMAs, so next-scale load and producer refill can overlap remaining promotion. Release does not necessarily wait for every FFMA; all required consumer arrivals still must occur before producer reuse.

The producer's 0x2210 phase query -> 0x2220 branch is on **math release**, not a raw weight-load result. In the fresh retained source capture, 0x2220 receives 6258 not-issued long-scoreboard samples, consumer branches 0x3b60/0x4ed0 receive 1396/1453, and wait0 at 0x3bc0 receives 1215 not-issued barrier samples. These are correlated instruction samples, not cycles or an additive runtime partition.

A slot is not just “empty and loading” or “full and running MMA.” It may be in transfer, ready but awaiting software consumption, copied to registers but not converted, or still protected by asynchronous operand use. The producer and consumer also execute ordinary instructions between engine submissions. Both DRAM and Tensor can be underutilized while those software dependency paths execute.

## Optimization experiments driven by these observations

### Accepted: ordinary vector output

`use_tma_c: false` selects the existing shared-to-vector-global epilogue. It retains TMA for A/B/scales and all GEMM tiles/arithmetic. It removes the dynamic output tensor-map update path observed in the prologue: descriptor stores, GPU fence/error-barrier/invalidate sequence and associated synchronization. It also changes output writeback. This attacks the measured tile-boundary budget, not input TMA precision or padding.

The fresh NCU stage-equivalent budget falls by approximately **33.53 cycles**, with nearly unchanged total DRAM traffic. The source-profile tensor-map-associated barrier hotspot at retained 0x3210 disappears. Aggregate not-issued barrier samples decrease from 9091 to 6011, and long-scoreboard samples from 11876 to 8688. Different sampling passes and binaries prevent treating these count reductions as saved cycles.

### Rejected: move next B conversion earlier, retain one partial accumulator

`harness/make_b_prefetch.py` supplies separate next-B registers, preconverts 1/2/4 K32 slabs after next raw LDS, and accepts them after the current group is promoted. There is no second partial-C buffer and no tile change.

Initial clean five-block results: vector-output control 1.273655 ms; one slab 1.246907; two slabs 1.281513; four slabs 1.300008. All full outputs match bitwise and no candidate spills. Independent seven-block validation gives **1.270562 control versus 1.273172 one-slab**, so the apparent extra gain is not stable. The same one-slab change with TMA output is 1.376964 ms versus retained 1.308498 ms.

SASS inspection shows the intended next-slab conversion is sunk past wait0 in the ordinary one-slab binary. At 0x36c0/0x3700 it loads next raw data, at 0x3710 it waits, and only afterward does the next conversion execute/interleave with promotion. Source reordering did not establish the intended MMA/conversion overlap. The same tracing scheme shortens the instrumented gap, but does not reproduce a production throughput improvement; this is a concrete reason not to optimize the probe's gap metric in isolation.

A restricted explicit-dependency control computes an always-true predicate from all four valid converted INT4-to-FP8 words and predicates the completion wait. Every converted byte is in 0x00..0x07 or 0x81..0x88, so their OR cannot equal 0xffffffff. This is an isolated diagnostic, not an installed generic implementation.

That control produces **16 static DEPBAR-zero instructions for 16 QGMMAs**, compared with **4 for 16** in the native loop. A concrete dependency is:

```sass
0x3390 QGMMA ... R24, R72, ...        # asynchronously reads R72..R75
0x33f0 WARPGROUP.DEPBAR.LE gsb0,0
0x3400 SHF ... R72,...               # overwrites an operand register
```

The generated register allocation reuses still-live operand registers; additional waits protect those writes. There is no local-memory spill. Not-issued barrier samples rise to **18934**, with 1508 samples on the new wait at 0x33f0. The graph control is **1.260957 ms**, the forced version **1.451564 ms**; Tensor/DRAM activity falls to **42.10% / 47.28%**. The attempted ordering constraint introduces a new serialization mechanism. This failure does **not** prove that an ideal correctly scheduled early-conversion implementation would be slower.

### Other controls, all fixed tile

- Serializing MMA completion before the next-ready query was approximately neutral in paired timing; it changes register/scheduling details, so it is not an exact overlap-cycle subtraction.
- Explicit elected TMA leaders and a one-warp producer with unchanged launch/register resources regressed.
- Converting all K32 slabs before a QGMMA burst gave no stable gain. Ordered alternating math-group issue and per-tile phase delays regressed.
- A single bulk copy for the 256-byte scale slab did not show an isolated repeatable benefit; a combined output/unroll variant was slightly faster in one batch but not accepted as a separately established improvement.
- Direct register-to-global output matched numerically but lost the benefit of the coalesced shared-to-vector-global writer.

Raw logs/configs, including compiler errors and GPU-interference rejections, remain in the archive. No failed or diagnostic candidate is installed.

## Validation, delivery and remaining gap

All accepted configuration runs compare **83,886,080 outputs bitwise** to the immutable original Humming reference, with sampled independent FP32 checks. Two additional seeds and a 512-expert boundary distribution containing empty experts and sizes through 257 pass. Memcheck and synccheck report **zero errors**. The ordinary one-slab candidate also passed these checks, but is rejected for lack of stable performance benefit. The forced control is only validated on the full original fixture and is rejected.

Recommended explicit configs: `harness/recommended.json` for the harness, and `harness/recommended_tuning.json` for Humming's tuning JSON. They select vector output using the retained optimized headers. **Editable Humming's defaults and source headers were not replaced this round.** The recommended option must be passed explicitly; there is no claim that a default benchmark invocation now automatically selects it. Existing unrelated package changes are preserved, `git diff --check` passes, and no commit/PR was made.

Installed header hashes remain:

- `datatype/dequant_single.cuh`: `a107d41a1e6560315ae2c2b7e9776819db6f4f0ac8808eac2e0aec2c7e8bab0d`
- `mma/wgmma.cuh`: `51ae6c236de93293fd799ab92f68310eee60025177e1d9ab7661e5873b82ac34`

Machine identity: GPU0 UUID `GPU-0d751894-d656-ec9a-8dbd-6c27da830c5a`, 132 SMs, 80 GiB class, SM90; driver label NVIDIA L20Y on the user-designated H800 machine. Environment `/opt/sglang-cu130`, PyTorch 2.14.1+cu130, NVRTC 12.9, NCU 2025.2.1. Original revision `bb9f595d3bcecb6c241536aa0795528ffbfb7410`; real-routing fixture SHA256 `b7a64c0fa8f3b14d560aa0f0d25145f993ce5ebe3c1c92d2ed29873e1dfa2b54`.

At the accepted profile's fixed work/traffic, 80% Tensor requires about another **34%** reduction in elapsed cycles, or 80% DRAM about **27%**. The probes localize substantial reuse/promotion/feeding and tile-boundary windows, but do not establish an exact native four-way exposed-latency decomposition. In particular, actual hardware TMA-completion and MMA-completion timestamps are not directly measured. A stronger result would require maintaining independent asynchronous operand lifetimes and improving the actual generated issue schedule, without the inserted drains seen above. Current results explain the tested failures; they do not establish that 80% is impossible.

## Reproduction and references

See [README.md](/gxl-workspace/humming_stage_20261205/README.md), scripts under `harness/`, exact source overlays, `artifacts/cubin_manifest.json`, and archived CUBINs. `analysis/timeline.json` preserves all per-role numbers and intersection samples. Every full/source profiling attempt has a separate directory and commands in its collection script.

NVIDIA primary references: [Hopper asynchronous TMA](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#tensor-memory-accelerator), [PTX asynchronous WGMMA and register lifetimes](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), [NCU profiling overhead](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#overhead), and [NCU source metrics](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html). Software-patched source counters and PC samples are separate measurements; neither is an exact instruction-duration trace.
