> Historical report, measured on 2026-12-05 and archived on 2026-12-06. Statements about uncommitted code or installation describe that historical point. The current disposition and corrections are in ../../HISTORY.md. External artifact links resolve on slime_dev1 under `/gxl-workspace/humming_fixedtile_20261205`.

# Fixed-tile instruction-issue optimization of Humming W4A8

## Result and scope

**The fixed-tile implementation improves whole-call time from 1.435392 ms to 1.319515 ms (8.07% lower time), and Tensor Core activity from 44.11% to 50.16%. The requested <=0.8 ms or >=80% target is not achieved.**

This iteration follows the user's correction: keep the original CTA tile **96x128x128**, warp shape **96x16x128**, **four stages**, **one CTA per SM**, **one complete-call kernel**, and **one stream**. Expert routing, padding and output work are identical. No bucket dispatch, tile-size reduction, Stream-K or concurrent graphs are used. The two selected headers are installed in editable Humming. Earlier bucket-related edits are preserved but are not part of this result.

Original Humming HEAD: `bb9f595d3bcecb6c241536aa0795528ffbfb7410`. Remote source: `/gxl-workspace/github/humming`. Isolated workspace: `/gxl-workspace/humming_fixedtile_20261205`. GPU 0 UUID: `GPU-0d751894-d656-ec9a-8dbd-6c27da830c5a`. The driver identifies this user-provided H800 machine as **NVIDIA L20Y, SM90, 132 SMs, 80 GB**. Environment: `/opt/sglang-cu130`, PyTorch 2.14.1+cu130, driver 570.148.08. Humming's native NVRTC is **12.9**, despite the cu130 environment; CUDA 13 compiler alternatives were tested separately and not selected.

## Baseline alignment and measurement

The preceding reproduction already measured the same original fixed configuration at 1.41594 ms (`../humming_h800_20261205/results/concurrent.json`) against the historical 1.41515 ms. This follow-up uses a frozen original-source package, restored before any bucket modifications. Its current paired mean is 1.43539 ms. We do not normalize this to the historical number or compare a new candidate against an assumed 1.415 ms constant.

The fixture is unchanged: 512 experts, 40960 routed rows, per-expert `[M_e,4096] x [4096,2048]`, FP8 activations, INT4 weights and group-128 BF16 scales. Fixture SHA256: `b7a64c0fa8f3b14d560aa0f0d25145f993ce5ebe3c1c92d2ed29873e1dfa2b54`.

Both captured graphs share the exact same prepared tensors. Packing, compilation and correctness checks are outside timing. Each block warms up 10 times and times 100 complete replays with one CUDA-event interval, synchronizing at the end. Nine paired blocks alternate forward/reverse backend order. No profiler is enabled for these measurements.

| Graph | Paired mean (ms) | Sample stddev (ms) | Min-max (ms) |
|---|---:|---:|---:|
| Original fixed baseline | 1.435392 | 0.012408 | 1.410702-1.449633 |
| Fixed-tile final | 1.319515 | 0.013372 | 1.297745-1.334863 |

Raw results: [final_clean.json](/gxl-workspace/humming_fixedtile_20261205/results/final_clean.json). GPU clocks are not manually locked; before/after telemetry is retained. Other short-lived GPU processes appeared during several experiments. The harness rejects blocks with another compute PID before or after timing. `combined.json`, `stages.json`, `final.json`, and `installed_final.json` contain rejected measurements and are **not** performance evidence. Their corresponding clean reruns are separately named; failed logs are retained.

## Selected implementation

1. **Replace the normalized UInt4-to-FP8 bit mapping with packed IMAD.** For each byte, the original mapping is `n` for n=0..7 and `n+121` for n=8..15. Compute `low = val & 0x0f0f0f0f`, `sign = (val >> 3) & 0x01010101`, and `mad.lo.u32(sign,121,low)`. The largest byte result is 136, so there is no carry between bytes. This preserves the exact FP8 bit pattern; scale representation and floating-point arithmetic are unchanged. The general zero-point path is unchanged.
2. **Interleave conversion and WGMMA issue.** Original order: convert all four existing K32 operands, issue four WGMMA instructions, wait, promote the group partial with its scale. New order: convert operand 0, fence/issue WGMMA 0, convert operand 1, fence/issue WGMMA 1, and similarly for operands 2/3; then keep the original wait and promotion order. Register-operand fences keep all asynchronous inputs alive through completion. This avoids waiting for the entire K128 group's conversion before issuing its first MMA.

K32 is the granularity of the **existing WGMMA instructions**. The CTA K tile and quantization group remain **128**; this is not splitting the workload into smaller tiles or more launches. The new issue schedule has a compile-time guard for the measured W4A8 96x128x128 case and excludes SS, ldmatrix dequantization and fused E8M0 scaling paths.

Changed files: `humming/include/humming/datatype/dequant_single.cuh` and `humming/include/humming/mma/wgmma.cuh`. Review [humming_fixed_tile.patch](/gxl-workspace/humming_fixedtile_20261205/humming_fixed_tile.patch). No heuristic, scheduler, Python dispatch or tensor-layout change is required for this fixed-tile implementation.

## Hardware evidence

Final full NCU reports include imported source, line information and SourceCounters. `PmSampling` was also requested, but this setup exposed no `pmsampling:` metric arrays; no time-series conclusion is claimed. The unavailable CTC-link counters in the NCU warning are not used. NCU durations are diagnostic measurements and are not substituted for unprofiled graph latency.

| Metric | Original | Final |
|---|---:|---:|
| NCU duration (ms) | 1.5647 | 1.3885 |
| Tensor pipe active / elapsed (%) | 44.1128 | 50.1640 |
| DRAM active / elapsed (%) | 50.0941 | 55.8513 |
| Issue-active / active cycles (%) | 49.5133 | 51.3391 |
| Eligible warps per scheduler active cycle | 0.7664 | 0.8047 |
| Achieved warp occupancy (%) | 18.7498 | 18.7498 |
| Executed warp instructions (million) | 573.2755 | 521.9097 |
| DRAM throughput (TB/s) | 1.6792 | 1.8723 |

The reported DRAM percentage is `dram__cycles_active.avg.pct_of_peak_sustained_elapsed`, the available device activity/throughput component. The generic `dram__throughput...` metric is absent; it is not silently filled with a fabricated value.

Both kernels allocate 168 registers/thread and 116736 bytes shared memory/block, with **zero dynamic local loads/stores**. NCU reports both the register and shared-memory occupancy limits as one block/SM. The producer/consumer register split remains 40/232. Achieved occupancy remains 18.75%; the improvement is not an occupancy or padding change.

Dynamic QGMMA count is **10,829,824** for both, and FFMA count **129,957,888** for both. These identical counts independently confirm unchanged tensor work and scale-promotion work. Executed warp instructions fall from **573,275,488 to 521,909,736**, about 8.96%. The isolated IMAD change alone removes a substantial part of the conversion sequence; instruction scheduling then supplies a smaller additional gain. The scalar conversion and promotion work has not disappeared.

Reports: [baseline](/gxl-workspace/humming_fixedtile_20261205/profile/base_verified/reports/full.ncu-rep), [final](/gxl-workspace/humming_fixedtile_20261205/profile/final_verified/reports/full.ncu-rep). Exports and source hotspots are under each `analysis/` directory. [instruction_mix.json](/gxl-workspace/humming_fixedtile_20261205/profile/final_verified/analysis/instruction_mix.json) records dynamic opcode counts and normalized PC samples.

## Why the attempted next optimizations stopped helping

Low aggregate DRAM and Tensor activity alone do not identify a unique cause. The source, SASS, counter changes and controlled experiments here support a software feed/issue bottleneck:

- At the final state, only **0.805 warps are eligible per scheduler active cycle**, and issue is active on **51.34%** of active cycles. There is still considerable unscheduled capacity. One CTA/SM leaves few independent consumers to hide gaps in this specific mainloop.
- Each K128 scale group still requires **48 FP32 FFMA instructions per consumer thread** to promote its partial accumulator. Conversion and promotion occupy the scalar instruction streams around WGMMA. The original scalar accumulation order is retained for exact output equivalence.
- The leading producer-side long-scoreboard hotspot is the mbarrier wait for **consumer stage release** (`g2s_pipeline.cuh:388`), followed by producer synchronization. It cannot be interpreted as direct evidence of HBM saturation. Consumer/source samples also show conversion waits, integer-pipe throttling, WGMMA waits and FFMA dispatch stalls.
- A genuinely asynchronous **dual-partial pipeline** was implemented. Its fully unrolled SASS contains **31 wait_group<1> and one wait_group<0>**, not a compiler-serialized all-wait-zero loop. Initial variants spill. With IMAD and ptxas register-usage level 0, the selected dual diagnostic has **no dynamic spill**; nevertheless, it is about 1.342 ms versus roughly 1.333 ms for the simpler slab schedule in that paired run. Its issue-active ratio drops to **44.09%**, eligibility to **0.740**, and Tensor activity is **48.57%**. It executes fewer instructions overall, but exposes more dispatch and dependency stalls. The normalized dispatch-stall share of PC samples rises from about **9.26% to 13.28%** and math-pipe-throttle share from **3.96% to 5.50%** in that comparison. More overlap in source does not guarantee more issued work per cycle. These samples do not prove a particular register-bank-conflict mechanism.

| Tested direction | Observed outcome / reason not selected |
|---|---|
| Delayed epilogue address/state preparation | No stable baseline gain; moving source statements alone did not remove dual-pipeline spill. |
| Producer registers 40 -> 24 | More consumer registers did not by itself improve the original fixed baseline. |
| NVRTC 12.9 -> 13.0 | Correct, but no substantial stable gain; native compiler retained. |
| Dual partial accumulators with default allocation | Correct; stack/spill traffic offsets added overlap. |
| Dual pipeline, register-usage 0 | No spill and real wait_group<1>, but lower issue efficiency; about 1.342 ms. |
| Write-only first WGMMA destination constraints | Correct in tested cases; allocator behavior worsened (up to 200-byte stack), not selected. |
| 3 / 5 / 6 stages | About 1.498 / 1.395 / 1.390 ms in the stage comparison versus 1.328 ms for original four stages. |
| Consumer unroll 1 / 2 instead of 4 | About 1.488 / 1.436 ms; extra loop/control dependencies hurt. |
| Producer unroll 4 | About 1.320 ms versus 1.328 ms, too small and inconsistent to justify changing baseline tuning. |
| Remove extra initial fence / batch two slabs | About 1.328 / 1.331 ms versus 1.317 ms for the retained schedule in that run. |
| One active producer warp | Correct, but about 1.389 ms; reducing idle producer work did not improve the critical consumer path. |

These are measurements of the listed implementations, **not a proof that 80% is impossible**. The tested incremental changes have not removed the scalar conversion/promotion dependency chain or supplied enough independent ready work. A stronger improvement would need a different ownership/lifetime design for conversion or scale promotion that actually improves issue efficiency without introducing spill or extra bandwidth, followed by the same correctness and profiling checks. No performance claim is made for such an unimplemented design.

There is also a separate bandwidth requirement near the requested latency: final NCU records **2.599622 GB** of total DRAM traffic. If that traffic remains unchanged, 0.8 ms requires **3.250 TB/s**, about **96.9%** of the counter-derived **3.352 TB/s** sustained-peak rate. This is a necessary throughput calculation under the measured traffic assumption, not a proof of impossibility; unprofiled cache behavior or a different reuse strategy can change traffic. Thus fixing issue alone must eventually drive memory close to peak, too.

## Correctness and installation

- Seeds 20261203, 20261204 and 20261205: all **83,886,080 outputs** are finite and bitwise equal to original Humming, relative RMSE 0 and maximum absolute error 0. Seed 20261203 additionally uses the immutable original-output tensor.
- A 512-expert boundary distribution with 40960 total rows, empty experts and expert sizes from 0 through 257 also matches bitwise. Independent sampled FP32 checks are recorded outside timing.
- Memcheck on the boundary distribution: **0 errors**. Synccheck on the selected candidate and original fixture: **0 errors**, with `--num-cuda-barriers 1024` (the baseline already requires explicit barrier capacity in this tooling setup).
- Python harness syntax checks and editable checkout `git diff --check` pass. No claim of running the repository's entire dtype/architecture test suite or an unavailable linter is made.
- Only the two selected headers were applied to editable Humming. The existing four bucket-related file edits were preserved. This benchmark invokes the ordinary complete-call GEMM path; no commit or PR was created.

An independent post-installation run imports `/gxl-workspace/github/humming/humming/__init__.py` directly, with no isolated package on PYTHONPATH. Five alternating blocks measure **1.432431 ms -> 1.308768 ms (8.63% lower time)**, and all outputs remain bitwise equal. See [installed_clean.json](/gxl-workspace/humming_fixedtile_20261205/results/installed_clean.json). The separate ten-replay torch-profiler trace contains exactly **10 Humming kernels** (one per call); its mean kernel duration is 1206.60 us, a separate diagnostic measurement that is not used for the performance claim. Installed header SHA256 values match the selected candidate sources exactly.

Commands and artifact locations are in [README.md](/gxl-workspace/humming_fixedtile_20261205/README.md). The remaining gap is explicit: another **39.4%** time reduction is needed from this candidate to reach 0.8 ms.
