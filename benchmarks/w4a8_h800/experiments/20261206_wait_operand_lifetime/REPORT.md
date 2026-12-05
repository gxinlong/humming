# Wait-bound B operand lifetime: rejected at SASS gate

Date: 2026-12-06. Parent: `3b806fa` on `feat/0.1.18-dev`. Status: **rejected at compile/SASS gate**, not numerically or performance validated. Production headers and tuning defaults are unchanged.

## Hypothesis and changes

The requested goal is to preconvert one next-group K32 operand into a separate B register buffer while current WGMMA remains in flight, without extra completion waits. Start from the installed IMAD+slab headers and explicit vector-output configuration, preserving CTA 96x128x128, four stages, 384 threads, one CTA/SM and one stream.

Reuse the previous one-slab next-B buffer, but bind all 16 current B registers as `+r` operands of the inline-PTX wait instruction. Provide the four next-B registers as separate inputs. A second variant also puts an OR/predicate dependency on the next converted values inside that asm to prevent conversion from sinking after the wait. Test native register-usage level 10 and level 0 for both variants. This is an attempted compiler lifetime constraint, not a claim of physically distinct allocated registers.

## Compile-only procedure and result

`harness/compile_lifetime.py` uses the saved exact layer/compute configuration with `HummingKernel.prepare_kernels`, retrieves the returned kernel ID, and disassembles its CUBIN with CUDA 12.9 nvdisasm/cuobjdump. It does not execute GEMM, perform correctness checks, time a graph or collect fresh NCU counters. The retained and ordinary unforced-prefetch builds serve as structural controls.

| Candidate | Static QGMMA | WARPGROUP.DEPBAR | Stack/local bytes | Decision |
|---|---:|---:|---:|---|
| Retained vector-output control | 16 | 4 | 0 / 0 | Keep control |
| Ordinary unforced one-slab prefetch | 16 | 4 | 0 / 0 | Historical control, not newly promoted |
| Wait-tied operands, usage 10 | 16 | 16 | 0 / 0 | Reject extra waits |
| Wait-tied operands, usage 0 | 16 | 16 | 0 / 0 | Reject extra waits |
| Wait-tied plus predicate, usage 10 | 16 | 16 | 0 / 0 | Reject extra waits |
| Wait-tied plus predicate, usage 0 | 16 | 16 | 0 / 0 | Reject extra waits |

All report REG=168 in cuobjdump and retain consumer/producer limits 232/40. The cuobjdump SHARED=1024 entry is static shared memory only, not the complete dynamic launch allocation. The first console log counted ordinary `DEPBAR.LE` separately and printed 1 for each candidate; the full opcode dictionary was correct. Use `lifetime_01_compile_verified.json` and its log for the corrected **WARPGROUP.DEPBAR** classification and explicit kernel-ID association.

## Concrete SASS dependency

In `wait_tied_predicate_r10` (hash in the verified result), QGMMA at **0x3390** reads R72..R75, a wait-zero appears at **0x33f0**, and SHF at **0x3400** overwrites R72 for another conversion. The wait-tied-only build moves the same pattern to R76..R79: QGMMA **0x3260**, wait-zero **0x32c0**, SHF writing R76 **0x32d0**. See `sass_evidence.txt`.

Thus the source-level separate array and tied asm operands do not enforce physical separation. Both allocator levels retain additional serialization. No extra-wait candidate passes the requested SASS prerequisite, so this attempt does not spend GPU benchmark time on it and does not claim a new speed or utilization result. This failure is specific to these constraints; it does not disprove other lifetime designs.

The asynchronous input/accumulator access rules require completion before accessing live operands; see the [CUDA 12.9 PTX ISA](https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-wait-group). The experiment does not remove required waits to manufacture overlap.

## Next investigations still pending

An effective independent-buffer lifetime design, early B/scale prefetch with the current scale preserved, release independent of next-ready waiting, and delayed scale/two-partial scheduling still require implementation and validation. In particular, delayed previous-group scale promotion while the next MMA writes needs both previous and current partial values alive alongside the persistent final accumulator; merely shifting loop calls does not eliminate that storage. This is a source-level liveness observation, not a completed register-budget comparison or benchmark of the proposed scheduler.

All candidate header patches are against the exact parent commit. Large CUBIN/full disassembly artifacts remain external with hashes. The historical recommended implementation remains unchanged.
