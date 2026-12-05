from pathlib import Path
import shutil,json,os
root=Path('/gxl-workspace/humming_stage_20261205');base=Path(os.environ.get('PREFETCH_BASE','/gxl-workspace/humming_fixedtile_20261205/imad_slab/humming/include'))
cs=json.loads((root/os.environ.get('PREFETCH_CONFIG','harness/legacy_output_final.json')).read_text())
for count in ([1] if os.environ.get('PREFETCH_PROBE') else [1,2,4]):
 name='mma_gap_prefetch' if os.environ.get('PREFETCH_PROBE') else f'b_prefetch_{count}';dst=root/name/'include';shutil.copytree(base,dst,dirs_exist_ok=True)
 p=dst/'humming/mma/wgmma.cuh';s=p.read_text()
 needle='    if constexpr (!kSlabPipeline) transform_b_range(buffer_id, iter_id, 0, kUsePackedKLayout ? kNumKSlabs : (WarpShape::N / (MmaShape::N / 4)));'
 assert needle in s
 s=s.replace(needle,needle+f'\n    if constexpr (kSlabPipeline) transform_b_range(buffer_id, iter_id, 0, {count});',1)
 s=s.replace('        transform_b_range(buffer_id, iter_id, k, k + 1);',f'        if (k >= {count}) transform_b_range(buffer_id, iter_id, k, k + 1);',1)
 marker='  CUDA_INLINE\n  void issue(uint32_t stage_id, uint32_t iter_id) {'
 code=f'''  CUDA_INLINE void preconvert_next() {{
    static_assert(kSlabPipeline && !Ctx::kHasZeroPoint && Ctx::kWeightScaleGroupSize == 128);
    PRAGMA_UNROLL
    for (uint32_t k = 0; k < {count}; k++) {{
      dequant<ElementQB, ElementB, false, false, kNumWarpShapeNSplits>(regs_qb[0], reinterpret_cast<uint32_t*>(regs_b[1][0][k]), k, nullptr);
    }}
  }}
  CUDA_INLINE void accept_prefetch() {{
    PRAGMA_UNROLL
    for (uint32_t k = 0; k < {count}; k++) {{
      PRAGMA_UNROLL
      for (uint32_t r = 0; r < sizeof(typename MmaOpClass::BRegisters)/sizeof(uint32_t); r++) regs_b[0][0][k][r] = regs_b[1][0][k][r];
    }}
  }}
'''
 assert marker in s;s=s.replace(marker,code+'\n'+marker,1);p.write_text(s)
 p=dst/'humming/kernel/humming_ws.cuh';s=p.read_text()
 marker='''          if constexpr (Ctx::kWgmmaSplitIssueWait)
            mma.wait_and_promote(stage_id, warp_iter_id);'''
 assert marker in s;s=s.replace(marker,'          if (has_next_fragment) mma.preconvert_next();\n'+marker,1)
 marker='''            mma.transform_b(
                ((warp_iter_id + 1) % Ctx::kWarpIters) % 2,
                (warp_iter_id + 1) % Ctx::kWarpIters);'''
 assert marker in s;s=s.replace(marker,'            mma.accept_prefetch();',1);p.write_text(s)
 c=dict(cs[0],name=name,include_root=str(dst));cs.append(c)
(root/'harness'/('gap_prefetch_compare.json' if os.environ.get('PREFETCH_PROBE') else 'b_prefetch.json')).write_text(json.dumps(cs,indent=2))
if os.environ.get('PREFETCH_PROBE'):(root/'harness/mma_gap_prefetch.json').write_text(json.dumps([cs[-1]],indent=2))
