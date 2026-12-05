# 64-wide WGMMA with two rotating partial accumulators

Date: 2026-12-06. Status: correct, no-spill overlap achieved; performance rejected at four stages.

Hardware QGMMA.64x96x32 corresponds to CTA M=96 in Humming. Hardware N=64 uses CTA 64x128x128 / warp 64x16x128. Each partial falls from 48 to 32 FP32 registers per thread (remaining 2/3, reduction 1/3), as does final. Two 32-register partials plus final require 96 registers, equal to the original single 48-register partial plus 48-register final. B, scale, temporary and address state remain additional.

Reuse the prior ordered dual-partial algorithm with packed IMAD conversion. Test batch conversion and K32 conversion/issue interleaving, at register-usage levels 10 and 0. All four 64-wide versions compile without spill: REG=168, stack/local=0, 91136 dynamic shared bytes plus 1024 driver bytes. SASS has 128 static QGMMAs, 31 wait_group 1 and one final wait_group 0 in the fully unrolled K loop. Previous partial promotion is ordered into final while the next group is pending; old partial and scale remain live through their last reads. An additional 96-wide dual control has a 16-byte stack and is not timed as a no-spill candidate.

Example plain usage-10 SASS: next-group last QGMMA 0x3d00 writes R24..R55; wait1 0x3d10 completes the older group; arrival 0x3d20 releases its stage. The older partial is separately allocated. Subsequent next-ready/LDS instructions can be scheduled ahead of some old-partial FFMAs; source-level overlap does not mean every FFMA is fully hidden. SASS is ordering evidence, not direct hardware-completion timestamps.

All six timed configurations compare all 83,886,080 outputs bitwise equal to original Humming and pass sampled FP32 checks. Five alternating paired means:

| Configuration | ms |
|---|---:|
| control96 | 1.274249 |
| single64_s4 | 1.386417 |
| dual64_plain_r10_s4 | 1.422320 |
| dual64_plain_r0_s4 | 1.422645 |
| dual64_slab_r10_s4 | 1.449560 |
| dual64_slab_r0_s4 | 1.439766 |

CTA M=64 reduces padded rows from 63456 to 56320 (-11.25%), but increases output CTA tasks from 10576 to 14080 (+33.13%). Compare single64 vs dual64 to isolate the overlap design from these work/overhead changes.

Separate NCU captures (base-clock policy, not graph timing):

| Configuration | Tensor % | DRAM % | Issue-active | Eligible | Warp instructions M | DRAM read+write GB |
|---|---:|---:|---:|---:|---:|---:|
| control96 | 52.495 | 58.299 | 0.54066 | 0.85681 | 523.103 | 2.5960 |
| single64_s4 | 40.412 | 51.243 | 0.54528 | 0.88787 | 617.498 | 2.5684 |
| dual64_plain_r10_s4 | 39.387 | 49.211 | 0.47452 | 0.81788 | 550.926 | 2.5546 |

Traffic does not increase in these captures, so the observed regression is not explained by extra HBM bytes. Single64 executes about 18% more warp instructions than control96 despite less padded arithmetic. Dual64 reduces instructions versus single64 but issue-active falls from 54.53% to 47.45% and eligibility falls; that offsets the instruction savings. These correlations support remaining scheduling/dependency overhead, not a proven hardware ceiling or a specific register-bank cause. Measured dynamic local loads/stores are zero in all three profiles.

The first NCU collection was invalidated by the harness exclusivity check when another GPU PID was still present. It produced no accepted counters; the subsequent three captures passed. Failed logs are retained. No new extra-seed/boundary/sanitizer coverage is claimed for these rejected variants. Next test greater stage depth under measured shared-memory limits. Production is unchanged.
