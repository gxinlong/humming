# Real B lifetime use: scheduling succeeds, performance regresses

Date: 2026-12-06. Fixed CTA 96x128x128, four stages, one stream. Status: rejected for performance.

Keep all 16 current B register values live using a real post-wait PTX expression, instead of only empty/tied asm operands. For normalized no-zero-point UInt4-to-FP8 bytes, bits 4..6 are zero. OR the corresponding current operands, mask with 0x70707070, then OR these known-zero bits into the four next-B values. This preserves numerical values and costs real instructions, all included in timing. The inline PTX places the current-B reads after wait; ptxas can hoist read-only reductions but retains current B values without overwriting them before completion. This is a lifetime-control experiment, not a generally desirable production arithmetic change.

Both register-usage levels have 16 QGMMAs, 4 WARPGROUP.DEPBAR, REG=168, no stack/local memory and unchanged launch resources. At usage 0, the next-slab conversion at 0x38f0..0x3ac0 lies after the last current QGMMA at 0x3870 and before wait0 at 0x3af0. Converted values use R12/R13/R142/R146 while current inputs remain in R72..R87. Next scale LDS is also before wait. Thus the additional operand-overwrite waits are avoided. At usage 10, conversion still sinks after wait, despite the same wait count. Full SASS snippets and binary hashes are retained.

SASS proves issue ordering and distinct live registers, not the exact number of hardware cycles overlapped: no new timestamp probe was added here. Five alternating paired blocks give control 1.282227 ms, usage-10 1.421884 ms, usage-0 1.435969 ms. All 83,886,080 outputs match original Humming bitwise and sampled FP32 checks pass. No new NCU or sanitizer coverage is claimed. The scheduled overlap does not compensate for the constraint and surrounding schedule cost; do not infer that all early conversion schemes regress.

Production remains unchanged. Continue with release-before-next-ready and dual partials to address the scale-promotion dependency, rather than promoting this overhead-heavy lifetime workaround.
