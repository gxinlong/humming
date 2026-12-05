# Execution plan

1. Use compile-time ping-pong B indices directly in MMA, without accept-prefetch copying back. Prefetch next scale into its own buffer. Inspect forced ordering and normal ordering before correctness/timing.
2. Separate current completion from promotion and release before next-ready wait. Preserve all current-slot reads and current scale. Compare against the same 96 tile control.
3. Adapt the existing validated dual-partial algorithm to 64x128x128; compare single vs dual at the same tile to isolate overlap from padding changes. Use two partials and ordered final accumulation. Audit register budget/spills and MMA/FFMA overlap.
4. Test deeper rings permitted by exact shared-memory allocation, with same compute/stream configuration. Check continuous-ring boundary semantics and correctness for non-divisor depths.
5. Collect NCU for credible winners; document actual limitation if no stable improvement. Commit every attempt before starting the next.

Compile: python harness/compile.py --configs harness/<attempt>.json --output results/<attempt>_compile.json
Benchmark: CUDA_VISIBLE_DEVICES=0 python harness/bench_stage.py --mode paired --configs harness/<attempt>.json --reference /gxl-workspace/humming_h800_20261205/results/reference_20261203.pt --require-bitwise --rounds 5 --output results/<attempt>_paired.json
