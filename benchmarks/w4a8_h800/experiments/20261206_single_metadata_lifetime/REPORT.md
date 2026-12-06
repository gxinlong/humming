# Retained single-partial metadata lifetime optimization

Status: **retained** after five independent complete-call paired series and validation of the editable installation. Parent: `98e91851ea8d0fc26e39859588ef0cd892e9dbc6`, branch `feat/0.1.18-dev`. Date: 2026-12-06 (Asia/Shanghai). No push.

## Change and scope

Only the production scheduler changes. At the next-output-tile decision, reload the immutable shared total-M-block count and re-read `%nctaid.x`; at expert mapping, reload that expert's immutable token count and recompute its M-block count. These values no longer need to remain cached across the entire K loop. Volatile inline PTX preserves these intended rematerialization sites. The shared tables are initialized by `calc_m_blocks()` before a CTA barrier and lie outside the reused stage/output union. They are not modified by the producer or epilogue.

The compile-time guard confines this scheduling change to grouped-contiguous SM90 FP8-E4M3 x unsigned INT4 with BF16 group-128 scales, CTA 96x128x128, eight stages, warp specialization, WGMMA/TMA, vector output, raster-group-M=1, no Stream-K, no CTA group and no shared-memory reuse. Arithmetic, conversion, single partial accumulator, MMA waits, ring depth and streams are unchanged. Outside this guard the original scheduler expressions remain literal. The checked four-stage variant has identical native text before/after the change.

This transfers **part** of the dual-partial lifetime strategy; it does not transfer the dual accumulator or add register capacity. Hardware register allocation/occupancy did not improve. Rematerialization changes register assignment and compiler scheduling, and adds a small amount of metadata work.

## Complete-call performance

Fixed real routing: 512 experts, 40,960 routed rows, K=4096, N=2048, group=128. Each CUDA graph contains one complete grouped gate/up call, with conversion/JIT/weight preparation/checks outside timing. Each block uses 10 warmup replays followed by 100 event-timed replays; one final synchronization. Candidate order alternates by block. The second series starts in reverse order. All use physical GPU 0, UUID `GPU-0d751894-d656-ec9a-8dbd-6c27da830c5a`, SM90/132 SMs. The driver reports `NVIDIA L20Y` on the user-designated H800 machine. No other compute PID was allowed at timed-block boundaries.

| Independent process / raw file | Blocks | Control ms | Candidate ms | Time reduction | Paired wins |
|---|---:|---:|---:|---:|---:|
| paired_initial.json | 9 | 1.245288 | 1.223487 | 1.75% | 6/9 |
| paired_retest_reverse.json | 15 | 1.239588 | 1.218228 | 1.72% | 12/15 |
| paired_final.json | 15 | 1.252643 | 1.214229 | 3.07% | 14/15 |
| paired_production.json | 15 | 1.242381 | 1.228067 | 1.15% | 12/15 |
| paired_reproduction.json | 15 | 1.254461 | 1.224439 | 2.39% | 13/15 |

The conservative conclusion is a repeatable **roughly 1-3% complete-call reduction**, not the best single sample. Every series mean improves, with per-block noise and occasional losses retained in the raw arrays. The production-path and reproduction results use ordinary source compilation, not replacement CUBINs. The reproduction-entry validation initially failed to forward its smoke flag and therefore ran an additional 15-block timing series; those data are included rather than discarded. The forwarding was fixed and a separate smoke validation then passed without timing. This is grouped-GEMM complete-call performance, not model/request latency. Native text of that source and of the polished final source equals the tested winner.

## Other attempted lifetime transfers

| Transfer | Initial time vs control | Independent reverse retest | Decision |
|---|---:|---:|---|
| Delay output coordinate expansion | -0.96% | +0.18% | No stable benefit |
| Also delay global output address construction | +1.16% | Not repeated after regression | Rejected |
| Explicitly pack consumer phase bits | -0.66% | +0.17% | Identical native code to control; differences are noise |
| Scheduler limit/stride rematerialization only | -1.56% | -1.12% | Smaller benefit than combined candidate |
| Expert metadata rematerialization only | -0.71% | +0.32% | No stable standalone benefit |
| Scheduler + expert metadata | -1.75% | -1.72% | Retained after final source-path validation |
| Output + phase + metadata transfers | +1.54% | Not repeated after regression | Rejected |

Phase+metadata has identical native code to metadata alone; output+phase has identical code to delayed-output alone. Reduced maximum referenced register indices in the delayed-output variants did not translate into speedup. Rejected implementations remain isolated under `/gxl-workspace/humming_single_lifetime_20261206` without new commits on the development branch.

## SASS and NCU evidence

Both native and lineinfo builds have identical executable `.text` for each implementation. Control text SHA256: `6df3f88882d8b25d6af50daa99e741066ea1981a34e8db40e820cd74fe0ad547`; candidate: `583baa4395e68aaa44147dccb199ed56f399ab5ef60b9a0d4b551c7efa2d255b`.

Both complete kernels have 2,784 static SASS instructions. Their eight-stage bodies contain 32 QGMMA, 384 FFMA and eight `WARPGROUP.DEPBAR.LE gsb0,0`. Both allocate REG=168, producer=40/consumer=232, 384 threads, 201,728 dynamic shared bytes; STACK=LOCAL=0, no LDL/STL. No new wait or barrier. The static nvdisasm live-GPR peak is 150 -> 151; uniform-register counts at representative MMA PCs fall by one (first MMA 12 -> 11). These analyzer counts are not a proof of exact asynchronous hardware liveness or occupancy improvement.

The scheduling change is concrete: for unrolled stage 0, wait-to-slot-arrival instruction distance shrinks from 31 to 10, and preceding FFMA count from 26 to 6. For stage 6, it shrinks from 62 to 9, with FFMA count 48 -> 4. The other six stages are unchanged by this measure. See `analysis/wait_to_release_sass.json` for PCs. This permits earlier slot release in those two stages while retaining MMA/next-weight-prefetch ordering. **Instruction distance is not elapsed cycles.** Scale still depends on the single partial's completed MMA; this does not demonstrate scale overlap with the next group's MMA.

| Matched full NCU capture | Control | Candidate |
|---|---:|---:|
| Profiled main-kernel duration | 1.267840 ms | 1.244352 ms |
| Tensor active / sustained elapsed peak | 55.17% | 55.84% |
| DRAM active / sustained elapsed peak | 62.20% | 63.56% |
| Issue active / sustained active peak | 56.03% | 57.10% |
| Executed warp instructions | 517,571,376 | 518,369,536 |
| Long-scoreboard stalls / issue-active | 0.56545 | 0.45080 |
| Dispatch stalls / issue-active | 0.56863 | 0.56840 |
| Wait stalls / issue-active | 0.93377 | 0.94683 |

NCU used `--clock-control base`, full+PM sampling and separate SourceCounters; its replay timing is diagnostic and is not substituted for unprofiled complete-call timing. The biggest sampled long-scoreboard PC is a predicated BRA immediately after `SYNCS.PHASECHK.TRANS64.TRYWAIT` (relative 0x21e0/0x21d0). Source correlation maps this to `g2s_pipeline.cuh:388`, the producer waiting for its math/shared slot to become free. The branch consumes the barrier predicate. This locates the dependency but does not separate predicate return latency from actual slot availability. Aggregate dispatch stalls are essentially unchanged, and dynamic instructions slightly increase. Earlier release and changed allocation/scheduling are supported explanations; their individual causal shares have not been isolated. No claim is made that the remaining 80% target is impossible or achieved.

## Correctness and safety gates

- Original routing/seed 20261203: all **83,886,080 BF16 outputs** bitwise equal to the retained Humming reference in every paired series.
- Fresh original-routing seeds 20261204 and 20261205: complete output bitwise equal to a freshly computed original single-partial control. Seed 20261205 uses the final installed source.
- Boundary/empty-expert routing, seed 20261206, and highly skewed routing, seed 20261207: complete output bitwise equal. Skewed routing includes 1/95/96/97/191/192/193/255/256/257 rows, many empty experts, and 39,327 rows in expert 511.
- Each case independently checks 16 FP32-reference output elements at rtol=0.015, atol=0.012. Largest observed absolute sample error is 0.002391.
- Compute Sanitizer 12.9 memcheck (including default WGMMA checks) and racecheck, filtered to the actual `_Z7humming` kernel with one full launch on the boundary fixture: zero errors; zero race hazards/warnings. Logs and exact commands are included. This is targeted, not exhaustive shape/dtype sanitizer coverage.
- Final guarded source: checked four-stage control/candidate native text identical (`655e5c75702d0f6dc34f7f5a079cedf05a1f2b1e9694c9107441f3d17481fdb9`). Initial guard implementation altered compiler scheduling even when disabled; keeping original call-site expressions restored equivalence before promotion.

## Reproduction and artifacts

Environment: `/opt/sglang-cu130`, editable `/gxl-workspace/github/humming`, PyTorch 2.14.1+cu130, NVRTC 12.9 (`/usr/local/cuda/lib64/libnvrtc.so`), NCU 2025.2.1, cuobjdump/nvdisasm/compute-sanitizer 12.9. The initial scoped compile needed an explicit datatype header; failed compile logs remain in the external run directory and were not treated as measured candidates.

From this retained commit on `slime_dev1`, with GPU 0 idle:

```bash
source /opt/sglang-cu130/bin/activate
CUDA_VISIBLE_DEVICES=0 python benchmarks/w4a8_h800/experiments/20261206_single_metadata_lifetime/reproduce.py --work-dir /gxl-workspace/humming_single_metadata_retest --rounds 15
```

The reproduction script (including its optional `--smoke` mode) was executed successfully. It extracts the parent headers with `git archive`, uses the current source for the candidate, and compares outputs before timing. Its work directory must not already exist. The frozen harness retains optional diagnostic branches from prior investigations; this command enables only one kernel and one stream. The environment's installed CUTLASS module is imported by shared input helpers but CUTLASS is not benchmarked.

Small raw results, hashes, tuning, SASS summaries and full/source metric tables are in this directory. Large CUBIN/NCU and full source snapshots remain under `/gxl-workspace/humming_single_lifetime_20261206` with `artifact_manifest.json`; local mirror: `/Users/gaoxinlong/workspace/github/kda/profile/humming-single-lifetime-20261206/evidence`.

## Dual-partial archive and version policy

The explicitly requested archive is on **`codex/dual-partial-accumulator`**, separate worktree `/gxl-workspace/humming_dual_feature_archive_20261206`. Commit `f1ef358a37b4ea776cc4aed9bf9315395f5b24d0` preserves the 96-wide, zero-spill dual implementation; `4726bec7f848e3fa02bf9edb744a98ee629e0427` preserves reports, direct-SASS experiments, snapshots and manifests. It is marked archived/rejected, not a recommended performance path. Existing shared historical commits were not rewritten.

The current user instruction supersedes the earlier per-attempt commit rule: only stable complete-call improvements are promoted/committed on the development branch. Failed or diagnostic trials stay isolated without development commits; the user separately authorized the dual feature-branch archive. This commit contains the retained scheduler change and its evidence. No remote push or merge.
