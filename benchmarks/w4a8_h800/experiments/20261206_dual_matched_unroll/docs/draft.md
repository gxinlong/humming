# Dual partial instruction and issue audit

Verify the retained eight-stage improvement is committed. Diagnose the previous
64-wide single/dual comparison at fixed four stages, vector output and one stream.
The existing comparison also changes loop unrolling and operand conversion order.
Do not attribute all instruction reductions to accumulator double buffering.
Separate issued-work reduction from extra waiting and locate sampled stalls in SASS.
Preserve the retained 96-wide eight-stage configuration.
