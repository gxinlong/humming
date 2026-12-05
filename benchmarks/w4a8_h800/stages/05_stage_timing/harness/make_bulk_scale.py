from pathlib import Path
import json,shutil
root=Path('/gxl-workspace/humming_stage_20261205');base=Path('/gxl-workspace/humming_fixedtile_20261205/imad_slab/humming/include')
d=root/'bulk_scale/include';shutil.copytree(base,d,dirs_exist_ok=True)
p=d/'humming/memory/g2s_loader/loader_bs.cuh';s=p.read_text()
needle='''    if constexpr (kUseTma) load_tma<kCtaGroupSize>(smem_ptr, mbar_ptr);
    else load_legacy(smem_ptr);'''
assert needle in s
s=s.replace(needle,'''    if constexpr (!kUseTma && Ctx::kUseWgmma && Ctx::kUseWarpSpec && kIsGroup &&
                  BlockShape::K == kGroupSize && BlockShape::N == 128 && ElementBS::kBits == 16) {
      if (ctx.load_thread_id() == 0) {
        const uint32_t dst = cast_smem_ptr_to_uint(smem_ptr);
        const uint32_t barrier = cast_smem_ptr_to_uint(mbar_ptr);
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
          :: "r"(dst), "l"(gmem_ptr), "n"(256), "r"(barrier) : "memory");
      }
    } else if constexpr (kUseTma) load_tma<kCtaGroupSize>(smem_ptr, mbar_ptr);
    else load_legacy(smem_ptr);''',1);p.write_text(s)
p=d/'humming/memory/g2s_pipeline.cuh';s=p.read_text()
needle='''      if constexpr (kUseTmaBS) tma_load_bytes += SharedStorage::kStageBytesBS;'''
assert needle in s
s=s.replace(needle,'''      if constexpr (kUseTmaBS || (Ctx::kUseWgmma && Ctx::kUseWarpSpec && Ctx::kIsGroupWeightScale &&
                    Ctx::BlockShape::K == Ctx::kWeightScaleGroupSize && Ctx::BlockShape::N == 128 && Ctx::ElementBS::kBits == 16))
        tma_load_bytes += SharedStorage::kStageBytesBS;''',1);p.write_text(s)
cfg=json.loads((root/'harness/retained.json').read_text())[0];cs=[cfg]
for use_output in [True,False]:
 for unroll in [1,4]:
  c=dict(cfg,name=f'bulk_scale_c{int(use_output)}_u{unroll}',include_root=str(d),tune={**cfg['tune'],'use_tma_bs':False,'use_tma_c':use_output,'producer_stage_unroll':unroll})
  cs.append(c);(root/'harness'/f'{c["name"]}.json').write_text(json.dumps([c],indent=2))
for unroll in [1,4]:
 c=json.loads((root/'harness'/f'one_warp_same_resources{"_unroll4" if unroll==4 else ""}.json').read_text())[0];cs.append(c)
(root/'harness/bulk_scale.json').write_text(json.dumps(cs,indent=2))
