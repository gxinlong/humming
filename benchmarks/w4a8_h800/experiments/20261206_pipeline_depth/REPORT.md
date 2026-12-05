# Pipeline depth: retain eight stages on the original tile

Date: 2026-12-06. Status: retain as an explicit workload-specific tuning configuration after independent validation. CTA remains 96x128x128, warp shape 96x16x128, one CTA/SM, one kernel and one stream; use_tma_c=false remains selected. The only additional retained change is num_stages=4 -> 8. Production headers are unchanged.

## Capacity and sweep

Compile 19 configurations and time the 16 that fit shared memory without spills. All timed outputs match original Humming bitwise over 83,886,080 elements. The 96-wide ring fits through nine stages (223232 dynamic shared bytes); stage 10 requests 244736 and exceeds the opt-in limit. The 64-wide ring fits through 12 stages (230400 dynamic bytes); stage 13 requests 247808 and is excluded. All candidate cubins report 168 launch registers and no stack/local spill; compilation alone does not validate launch shared-memory capacity.

Five alternating paired blocks, in milliseconds:

| Configuration | Mean ms |
|---|---:|
| control96 | 1.263705 |
| single64_s4 | 1.398056 |
| dual64_plain_r10_s4 | 1.407866 |
| single96_s6 | 1.324028 |
| single96_s8 | 1.241131 |
| single96_s9 | 1.322285 |
| release96_s8 | 1.292405 |
| release96_s9 | 1.300547 |
| single64_s6 | 1.432845 |
| dual64_plain_r10_s6 | 1.432005 |
| single64_s8 | 1.362383 |
| dual64_plain_r10_s8 | 1.427187 |
| single64_s10 | 1.411522 |
| dual64_plain_r10_s10 | 1.418270 |
| single64_s12 | 1.447102 |
| dual64_plain_r10_s12 | 1.413430 |

The ordinary 96-wide eight-stage configuration wins this sweep. Combining early release with eight/nine stages regresses. Neither deeper 64-wide single partial nor dual partial beats the original-tile control. Increasing capacity is therefore not a monotonic speedup.

## Independent confirmation

| Batch | Blocks | Four-stage control ms | Eight-stage candidate ms | Time reduction |
|---|---:|---:|---:|---:|
| depth_paired.json | 5 | 1.263705 | 1.241131 | 1.79% |
| depth_final_paired.json | 7 | 1.266637 | 1.246878 | 1.56% |
| depth_confirmation.json | 9 | 1.278321 | 1.244888 | 2.62% |

This is a modest workload-specific gain with visible block variability, not a universal speedup. Each invocation uses the same paired input tensors, 10 warmups and 100 complete CUDA Graph replays per timing block, with only the final synchronization. Profiling is separate. The earlier 1.415 ms historical result is not used as a substitute for these fresh controls.

## NCU and interpretation

| Configuration | Tensor % | DRAM % | Issue-active | Eligible | Warp instructions M | DRAM GB | Shared bytes/block |
|---|---:|---:|---:|---:|---:|---:|---:|
| control96 | 52.626 | 58.702 | 0.54113 | 0.85782 | 523.103 | 2.5987 | 116736 |
| single96_s8 | 54.759 | 62.036 | 0.56037 | 0.87307 | 517.571 | 2.6516 | 202752 |

Tensor and DRAM metrics are `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed` and `dram__cycles_active.avg.pct_of_peak_sustained_elapsed`. All dynamic local load/store counts are zero. Larger staging provides more buffering/in-flight capacity, and measured issue efficiency improves slightly. No new producer timestamp probe was run, so this does not quantify exactly how much free-slot waiting was removed. DRAM bytes rise about 2% in these captures; the DRAM utilization increase includes both that traffic change and reduced profiler duration. Neither metric reaches 80%, and unprofiled latency remains above 0.8 ms.

## Correctness and delivery

- Original captured-routing fixture: full bitwise output equality in all three paired batches.
- Additional seeds 20261204 and 20261205: full bitwise comparison to freshly executed original Humming.
- 512-expert empty/boundary routing through size 257: full bitwise equality. The fixture is archived under harness/.
- Memcheck and synccheck: ERROR SUMMARY: 0 errors; synccheck uses --num-cuda-barriers 1024 as in the original validated setup.
- Independent sampled FP32 checks pass; these do not replace the full original-Humming comparison.

Update the explicit recommended tuning to eight stages after this evidence is committed. Preserve a four-stage control configuration. No library-wide heuristic/default change or remote push is implied. The larger shared allocation (202752 vs 116736 bytes/block) is the main resource tradeoff; occupancy remains one CTA/SM for this target.
