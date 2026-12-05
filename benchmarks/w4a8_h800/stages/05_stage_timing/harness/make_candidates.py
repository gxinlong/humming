from pathlib import Path
import json, shutil

root=Path('/gxl-workspace/humming_stage_20261205')
base=Path('/gxl-workspace/humming_fixedtile_20261205/imad_slab/humming/include')

def overlay(name):
    d=root/name/'include';shutil.copytree(base,d,dirs_exist_ok=True);return d

d=overlay('elect_tma')
for filename in ['loader_b.cuh','loader_bs.cuh']:
    p=d/'humming/memory/g2s_loader'/filename;s=p.read_text()
    s=s.replace('if (ctx.load_thread_id() == 0) {','if (ctx.load_thread_id() < 32 && warp_elect_leader()) {',1)
    p.write_text(s)
p=d/'humming/memory/g2s_loader/loader_a.cuh';s=p.read_text()
needle='''    if constexpr (Ctx::kUseUmmaSplitLoads) thread_id -= 32;
    if constexpr (Ctx::kUseWgmmaTmaAPack) {'''
assert needle in s
s=s.replace(needle,'''    if constexpr (Ctx::kUseUmmaSplitLoads) thread_id -= 32;
    if constexpr (Ctx::kUseWarpSpec && Ctx::kUsePackedKLayout && BlockShape::M == 96 && BlockShape::N == 128 && BlockShape::K == 128 && kMultiCastSizeA == 1) {
      if (thread_id < 32 && warp_elect_leader())
        tma_load_2d<1>(tensor_map_ptr, smem_ptr, mbar_ptr, col_offset, row_offset);
      return;
    }
    if constexpr (Ctx::kUseWgmmaTmaAPack) {''',1);p.write_text(s)

d=overlay('one_warp_same_resources')
p=d/'humming/kernel/humming_ws.cuh';s=p.read_text()
s=s.replace('    auto producer = ProducerPipeline(ctx);','    if (ctx.load_thread_id() < 32) {\n    auto producer = ProducerPipeline(ctx);',1)
needle='''  } else {
    asm volatile("setmaxnreg.inc'''
assert needle in s;s=s.replace(needle,'''    }
  } else {
    asm volatile("setmaxnreg.inc''',1);p.write_text(s)
p=d/'humming/utils/context.cuh';s=p.read_text()
needle='CUDA_INLINE static void sync_load_threads() { sync_part_threads<kNumLoadThreads, kNumThreads, kUseWarpSpec ? 2 : 0>(); }'
assert needle in s
s=s.replace(needle,'CUDA_INLINE static void sync_load_threads() { __syncwarp(); }',1);p.write_text(s)

d=overlay('serialize_ready')
p=d/'humming/kernel/humming_ws.cuh';s=p.read_text()
s=s.replace('''            consumer.wait_stage((stage_id + 1) % kNumStages);''','''            wgmma_wait<0>();
            consumer.wait_stage((stage_id + 1) % kNumStages);''',1);p.write_text(s)

base_cfg=json.loads((root/'harness/retained.json').read_text())[0]
cs=[base_cfg]
for name in ['elect_tma','one_warp_same_resources','serialize_ready']:
    cs.append(dict(base_cfg,name=name,include_root=str(root/name/'include')))
for name in ['elect_tma','one_warp_same_resources']:
    cs.append(dict(base_cfg,name=name+'_unroll4',include_root=str(root/name/'include'),tune={**base_cfg['tune'],'producer_stage_unroll':4}))
cs.append(dict(base_cfg,name='direct_output',tune={**base_cfg['tune'],'use_tma_c':False}))
(root/'harness/targeted.json').write_text(json.dumps(cs,indent=2))
for c in cs:(root/'harness'/f'{c["name"]}.json').write_text(json.dumps([c],indent=2))
