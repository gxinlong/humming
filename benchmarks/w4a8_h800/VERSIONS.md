# Retrospective version index

Created on 2026-12-06 on `feat/0.1.18-dev`; measurements were made on 2026-12-05. These commits split previously uncommitted work by implementation and investigation stage; they do not reconstruct nonexistent historical Git checkpoints.

Original base: `bb9f595d3bcecb6c241536aa0795528ffbfb7410`.

| Commit | Content |
|---|---|
| `55c11044cef5c7f7dcc440fcc08d2498e5ffff85` | feat(gemm): version opt-in expert bucket dispatch and baseline evidence |
| `c84b73ab4e1f8b131ada4e21ebaf4787e02f5b16` | perf(dequant): use packed IMAD for UInt4 to FP8 mapping |
| `6acdf8e03bcf939d53e0c51462b7c4012559809b` | perf(wgmma): interleave K32 conversion with MMA issue |
| `f1572a426aa872249156b086e753a19d97223bb5` | docs(bench): archive dual-group dispatch and SASS controls |
| `97fc0387ea57244b6e09e3e1e5f163b6d7b0899f` | docs(bench): archive fixed-tile role and overlap experiments |
| `41842a8e17d454761bf2d884e4eebcc94f6ed0b4` | perf(bench): select vector output for the fixed-tile W4A8 workload |

The consolidated-history commit adds README, HISTORY, WORKFLOW, this index, archive metadata and the scoped AGENTS rule. Find its actual hash with `git log --oneline -- benchmarks/w4a8_h800/VERSIONS.md`; a document cannot contain its own final commit hash. No push was performed.

## Installed source fingerprints at archival

- `humming/config/config.py`: `974b78d17049776bf8e65a8792ad51dc2ef2be121ec295553035ba9901bc180f`
- `humming/include/humming/datatype/dequant_single.cuh`: `a107d41a1e6560315ae2c2b7e9776819db6f4f0ac8808eac2e0aec2c7e8bab0d`
- `humming/include/humming/mma/wgmma.cuh`: `51ae6c236de93293fd799ab92f68310eee60025177e1d9ab7661e5873b82ac34`
- `humming/include/humming/scheduler.cuh`: `f6d8593599b9ac699c511f5638c820a5eb08e9a55e28f6244847af5cef96225b`
- `humming/ops/__init__.py`: `6c4902c6de28effb4d95677282b55d2ad60c60db4685517a686a02a012f8fb2e`
- `humming/ops/gemm.py`: `5aaccecbad9c11c78f50e417bf168218a4477e94efaaf3e75d9c50db3c9108d0`

## Subsequent attempts

- `3b806fa`: consolidated historical records and per-attempt versioning workflow.
- `experiments/20261206_wait_operand_lifetime`: first new SASS-gated attempt; retrieve its commit with `git log --oneline -- benchmarks/w4a8_h800/experiments/20261206_wait_operand_lifetime`.

## Completed overlap/depth follow-up

- `248351aa593d04a5e2f0db02be7ca161bbcff92c`: `20261206_direct_b_pingpong`.
- `7f95b1d918880c84d8d0b9f3413abacb3efb1502`: `20261206_real_b_lifetime`.
- `f66edfdb1d08f0af758f067594d170bf48575810`: `20261206_release_before_ready`.
- `8ae3e39b733564ef023c5bd05c8e34dd15488751`: `20261206_dual_partial_64`.
- `787a928d65f168bc310534bffc8803d0cdc283e3`: `20261206_pipeline_depth`.

The subsequent promotion commit updates only explicit recommendation/configuration and records; use `git log --oneline -- benchmarks/w4a8_h800/configs/recommended_tuning.json` to locate it.

- `ad394e76ee6876412c77f548d8bdb61b102a8d72`: promoted the validated explicit eight-stage configuration, preserving the four-stage control.

## Dual-partial causal audit

- `b5016d872fbb0c8efa66b3510e2bb9f0bacc241a`: initial instruction and PC stall decomposition.
- `00b166f3d43497ef516d38bafdb6033419d25140`: matched full-unroll single/dual control.
- `48aea8d447f75b133b8570577cee7c2c76e47e6c`: explicit K32 groups, isolated wait-immediate control and extended validation; experimental improvement, retained recommendation unchanged.

See [the corrected diagnosis](DUAL_PARTIAL_AUDIT_20261206.md).

## Single-partial metadata lifetime transfer

- Retained report: [20261206_single_metadata_lifetime](experiments/20261206_single_metadata_lifetime/REPORT.md). Locate the production commit with `git log --oneline -- humming/include/humming/scheduler.cuh`. Five independent complete-call series improve by 1.15-3.07%; zero spills, unchanged waits, full-output checks and targeted sanitizers pass.
- Dual route archived separately on `codex/dual-partial-accumulator`: implementation `f1ef358a37b4ea776cc4aed9bf9315395f5b24d0`, evidence `4726bec7f848e3fa02bf9edb744a98ee629e0427`. No push.
- The latest user gate commits only stable complete-call wins on the development branch; failed/pending trials remain isolated and uncommitted.
