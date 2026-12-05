# Follow-up contract, 2026-12-06

Parent: 80ddf1693f332a9d81734bd085d4af1790511fe1 on feat/0.1.18-dev.
Use GPU 0 on slime_dev1, /opt/sglang-cu130, original fixture and immutable original-Humming reference.
Target: >=80% DRAM or Tensor activity, or <=0.8 ms. Validate full output bitwise.

First isolate fixed CTA 96x128x128, one stream, B lifetime / early scale / early release.
The user additionally authorizes CTA M=64 (hardware WGMMA N=64), dual partials and deeper shared-memory rings.
Do not infer producer/consumer causality from aggregate utilization alone.

Register budget: hardware m64n96 has 48 FP32 accumulators/thread; n64 has 32.
At n64, two partials plus final need 96 registers, equal to the n96 single partial plus final.
Additional B/scale/address state still needs actual compiler resource verification.

Promotion: first inspect SASS for actual overlap and absence of extra serialization/spill, then compare complete outputs and same-run paired timings. Recheck a winner independently; run extra seeds, empty/boundary routes and sanitizers before promotion. Keep profiling separate. Use one current-branch commit per attempt, including rejected outcomes, with source patches/config/results/hash references. No push.
