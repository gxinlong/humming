# Execution plan

1. Capture source counters, scheduler statistics and dynamic opcode mix for the
   frozen single64 and dual64 plain binaries. Check exclusive GPU ownership.
2. Identify actual instruction deltas and consumer/producer stall PCs. Interpret
   samples as samples, not additive cycles or proof of a register-bank conflict.
3. If needed, build a single-partial full-unroll control with unchanged K32 schedule.
   Gate on SASS/no spills, compare full output with original Humming, then paired timing.
4. Archive exact patches/configuration, hashes, evidence and limitations in the
   current Humming branch. Commit each completed attempt before the next one.
