# <experiment ID>: <one concrete change>

- Date and status: proposed / pending validation / retained / rejected / diagnostic / invalidated.
- Parent commit and source patch or changed files:
- Host, GPU UUID, compiler and environment:
- Workload, fixture SHA-256 and exact tuning:
- Hypothesis and expected SASS/dependency change:

## Change

Describe the previous sequence, the new sequence, and the dependencies or instruction cost being changed. State whether tile, padding, launch/stream count, numerical order or resource allocation changes.

## Validation and paired timing

Record exact commands and result paths; correctness coverage and failures; all timing blocks; control/candidate means and variability; GPU interference checks; and any missing checks. Mark profiler and instrumented measurements separately.

## NCU and SASS evidence

Record CUBIN/report hashes, Tensor and DRAM counter names/values, issue/eligibility, registers/shared memory/spills, and relevant instruction offsets and dependencies. Separate observations from hypotheses. Explain probe overhead and which overlap attribution remains unresolved.

## Decision and version

State retained/rejected/diagnostic/incomplete, the evidence for that decision, the next question, the implementation commit when available, and external artifact paths/hashes. Do not call a noisy single run a stable gain or a failed implementation a hardware limit.
