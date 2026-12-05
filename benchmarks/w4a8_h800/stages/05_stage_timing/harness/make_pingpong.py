from pathlib import Path
import json,shutil

root=Path('/gxl-workspace/humming_stage_20261205')
base=Path('/gxl-workspace/humming_fixedtile_20261205/imad_slab/humming/include')
cfg=json.loads((root/'harness/retained.json').read_text())[0]
configs=[cfg]
for name,ordered,delay in [('batch_convert',False,0),('ordered_groups',True,0),('stagger128',False,128),('stagger256',False,256)]:
 d=root/name/'include';shutil.copytree(base,d,dirs_exist_ok=True)
 if delay:
  p=d/'humming/kernel/humming_ws.cuh';s=p.read_text();s=s.replace('      mma.transform_b(0, 0);',f'      mma.transform_b(0, 0);\n      if (ctx.n_warp_id() / 4 == 1) asm volatile("nanosleep.u32 {delay};");',1);p.write_text(s)
 else:
  p=d/'humming/mma/wgmma.cuh';s=p.read_text()
  s=s.replace('  uint32_t m_scale_offset = 0;', '  uint32_t m_scale_offset = 0;\n  uint32_t schedule_phase = 0;\n  bool schedule_first = true;',1)
  pos='''    fence_accumulators(delta_j);
    wgmma_fence();'''
  ins='''    if constexpr (kSlabPipeline) {
      transform_b_range(buffer_id, iter_id, 0, kNumKSlabs);
      PRAGMA_UNROLL
      for (uint32_t index = 0; index < sizeof(regs_b[0]) / sizeof(uint32_t); index++)
        warpgroup_fence_operand(reinterpret_cast<uint32_t *>(regs_b[buffer_id])[index]);
    }
'''
  if ordered:
   ins+='''    const uint32_t math_group = ctx.n_warp_id() / 4;
    if (math_group == 1 || !schedule_first) {
      mbarrier_wait(&ctx.smem.schedule_mbar[math_group], schedule_phase, "ordered math group issue");
      schedule_phase ^= 1;
    }
    schedule_first = false;
'''
  assert pos in s;s=s.replace(pos,ins+pos,1)
  s=s.replace('''      if constexpr (kSlabPipeline) {
        transform_b_range(buffer_id, iter_id, k, k + 1);''','''      if constexpr (false) {
        transform_b_range(buffer_id, iter_id, k, k + 1);''',1)
  if ordered:
   s=s.replace('    wgmma_commit();','    wgmma_commit();\n    mbarrier_arrive(&ctx.smem.schedule_mbar[math_group ^ 1]);',1)
  p.write_text(s)
  if ordered:
   p=d/'humming/utils/storage.cuh';s=p.read_text();i=s.rfind('};');s=s[:i]+'  alignas(16) uint64_t schedule_mbar[2];\n'+s[i:];p.write_text(s)
   p=d/'humming/kernel/humming_ws.cuh';s=p.read_text();needle='  bool pdl_waited = false;';s=s.replace(needle,'  if (threadIdx.x < 2) __mbarrier_init(&smem.schedule_mbar[threadIdx.x], 128);\n  __syncthreads();\n\n'+needle,1);p.write_text(s)
 c=dict(cfg,name=name,include_root=str(d));configs.append(c)
 (root/'harness'/f'{name}.json').write_text(json.dumps([c],indent=2))
(root/'harness/pingpong.json').write_text(json.dumps(configs,indent=2))
