from pathlib import Path
import shutil

root = Path('/gxl-workspace/humming_stage_20261205')
base = Path('/gxl-workspace/humming_fixedtile_20261205/imad_slab/humming/include')
dst = root / 'probe/include'
shutil.copytree(base, dst, dirs_exist_ok=True)
header = r'''#pragma once
#include <humming/utils/base.cuh>
#ifndef HTRACE_KIND
#define HTRACE_KIND 0
#endif
#ifndef HTRACE_DENSITY
#define HTRACE_DENSITY 16
#endif
#if HTRACE_KIND
template<class Ctx> CUDA_INLINE bool htrace_enabled(Ctx &ctx) {
  return blockIdx.x % HTRACE_DENSITY == 0 && (threadIdx.x & 127) == 0 &&
         ctx.trace_tile >= 16 && ctx.trace_tile <= 64 && (ctx.trace_tile & 15) == 0;
}
template<int Kind, class Ctx> CUDA_INLINE uint32_t htrace_begin(Ctx &ctx) {
  uint32_t stamp = 0;
  if constexpr (HTRACE_KIND == Kind) {
    if (htrace_enabled(ctx)) asm volatile("mov.u32 %0, %%clock;" : "=r"(stamp) :: "memory");
  }
  return stamp;
}
template<int Kind, class Ctx> CUDA_INLINE void htrace_end(Ctx &ctx, uint32_t begin) {
  if constexpr (HTRACE_KIND == Kind) {
    if (htrace_enabled(ctx)) {
      uint32_t end;
      asm volatile("mov.u32 %0, %%clock;" : "=r"(end) :: "memory");
      uint32_t index = (((blockIdx.x * 3 + threadIdx.x / 128) * 4 + (ctx.trace_tile / 16 - 1)) * 32 + ctx.trace_stage) * 2;
      asm volatile("st.global.v2.u32 [%0], {%1, %2};" :: "l"(ctx.params.locks + index), "r"(begin), "r"(end) : "memory");
    }
  }
}
#else
template<int Kind, class Ctx> CUDA_INLINE uint32_t htrace_begin(Ctx &) { return 0; }
template<int Kind, class Ctx> CUDA_INLINE void htrace_end(Ctx &, uint32_t) {}
#endif
'''
(dst / 'humming/utils/stage_trace.cuh').write_text(header)
p = dst / 'humming/utils/context.cuh'
s = p.read_text()
# Context is a struct with public state; add fields beside its params member.
needle = 'const KernelParams &params;'
if needle not in s:
    needle = 'KernelParams params;'
assert needle in s
s = s.replace(needle, needle + '\n#if HTRACE_KIND\n  int trace_tile = -1;\n  uint32_t trace_stage = 0;\n#endif', 1)
s = '#include <humming/utils/stage_trace.cuh>\n' + s
p.write_text(s)
p = dst / 'humming/kernel/humming_ws.cuh'; s = p.read_text()
s = s.replace('while (scheduler.get_next_block()) {', 'while (scheduler.get_next_block()) {\n#if HTRACE_KIND\n      ++ctx.trace_tile; ctx.trace_stage = 0;\n#endif')
s = s.replace('const uint32_t stage_id = consumer.get_stage_id(logical_stage_id);', 'const uint32_t stage_id = consumer.get_stage_id(logical_stage_id);\n#if HTRACE_KIND\n        ctx.trace_stage = slice_iter;\n#endif\n        auto trace_all = htrace_begin<1>(ctx);\n        auto trace_empty = htrace_begin<9>(ctx);\n        htrace_end<9>(ctx, trace_empty);')
s = s.replace('consumer.wait_stage((stage_id + 1) % kNumStages);', 'auto trace_wait = htrace_begin<2>(ctx);\n            consumer.wait_stage((stage_id + 1) % kNumStages);\n            htrace_end<2>(ctx, trace_wait);')
s = s.replace('s2r_pipe.load_stage_iter_data(stage_id, warp_iter_id + 1);', '{ auto trace_lds = htrace_begin<3>(ctx);\n              s2r_pipe.load_stage_iter_data(stage_id, warp_iter_id + 1);\n              htrace_end<3>(ctx, trace_lds); }')
s = s.replace('if (warp_iter_id == Ctx::kWarpIters - 1) consumer.arrive(stage_id);', 'if (warp_iter_id == Ctx::kWarpIters - 1) {\n              auto trace_arrive = htrace_begin<8>(ctx);\n              consumer.arrive(stage_id);\n              htrace_end<8>(ctx, trace_arrive);\n            }')
s = s.replace('      constexpr uint32_t kStageCycleIters', '      constexpr uint32_t kStageCycleIters')
needle='''          }
        }
      };

      constexpr uint32_t kStageCycleIters'''
assert needle in s
s = s.replace(needle, '''          }
        }
        htrace_end<1>(ctx, trace_all);
      };

      constexpr uint32_t kStageCycleIters''',1)
s = s.replace('      mma.zero_accum();', '      auto trace_tile_all = htrace_begin<14>(ctx);\n      auto trace_prologue = htrace_begin<12>(ctx);\n      mma.zero_accum();', 1)
s = s.replace('      mma.transform_b(0, 0);', '      mma.transform_b(0, 0);\n      htrace_end<12>(ctx, trace_prologue);', 1)
s = s.replace('      epilogue.call(mma.final_regs_c_as_ptr());', '      auto trace_epilogue = htrace_begin<11>(ctx);\n      epilogue.call(mma.final_regs_c_as_ptr());\n      htrace_end<11>(ctx, trace_epilogue);', 1)
s = s.replace('      if constexpr (Ctx::kIsIndexedGemm) ctx.row_index_buffer ^= 1;', '      htrace_end<14>(ctx, trace_tile_all);\n      if constexpr (Ctx::kIsIndexedGemm) ctx.row_index_buffer ^= 1;', 1)
p.write_text(s)
p=dst/'humming/mma/wgmma.cuh';s=p.read_text()
s=s.replace('void issue(uint32_t stage_id, uint32_t iter_id) {','void issue(uint32_t stage_id, uint32_t iter_id) {\n    auto trace_issue = htrace_begin<4>(ctx);')
s=s.replace('    wgmma_commit();','    wgmma_commit();\n    htrace_end<4>(ctx, trace_issue);',1)
s=s.replace('    wgmma_wait<0>();','    auto trace_wait = htrace_begin<5>(ctx);\n    wgmma_wait<0>();\n    htrace_end<5>(ctx, trace_wait);',1)
s=s.replace('    constexpr uint32_t kNumIters = kUsePackedKLayout ? 1 : (WarpShape::N / (MmaShape::N / 4) / kPackedKFactor);\n    constexpr uint32_t kRunKLoop', '    constexpr uint32_t kNumIters = kUsePackedKLayout ? 1 : (WarpShape::N / (MmaShape::N / 4) / kPackedKFactor);\n    constexpr uint32_t kRunKLoop')
needle='''    PRAGMA_UNROLL
    for (uint32_t k = 0; k < kRunKLoop; k++) {
      PRAGMA_UNROLL
      for (uint32_t j = 0; j < kNumIters; j++) {
        arith.may_apply_as_and_bs_on_wgmma_c'''
assert needle in s
s=s.replace(needle,'''    auto trace_scale = htrace_begin<6>(ctx);
    PRAGMA_UNROLL
    for (uint32_t k = 0; k < kRunKLoop; k++) {
      PRAGMA_UNROLL
      for (uint32_t j = 0; j < kNumIters; j++) {
        arith.may_apply_as_and_bs_on_wgmma_c''')
s=s.replace('''        arith.may_apply_as_and_bs_on_wgmma_c(regs_c_as_ptr(), j, k, iter_id, delta_m);
      }
    }
  };''','''        arith.may_apply_as_and_bs_on_wgmma_c(regs_c_as_ptr(), j, k, iter_id, delta_m);
      }
    }
    htrace_end<6>(ctx, trace_scale);
  };''',1)
p.write_text(s)
p=dst/'humming/memory/g2s_pipeline.cuh';s=p.read_text()
needle='''    mbarrier_wait(&ctx.smem.math_mbar[stage_id], phase, "Humming producer waiting for math stage");'''
assert needle in s
s=s.replace(needle, '    auto trace_wait = htrace_begin<7>(ctx);\n'+needle+'\n    htrace_end<7>(ctx, trace_wait);',1)
s=s.replace('''    if constexpr (kUseContinuousRing) {
      if (!pred) return;
      stage_id = ring_stage;
    } else stage_id = stage_id % kNumStages;''', '''    if constexpr (kUseContinuousRing) {
      if (!pred) return;
      stage_id = ring_stage;
    } else stage_id = stage_id % kNumStages;
    auto trace_load = htrace_begin<10>(ctx);''',1)
needle='''    if (pred) expect_tma_load<kHasTmaMBarrier>(mbar_ptr, load_bytes.x);'''
assert needle in s
s=s.replace(needle,needle+'''\n    htrace_end<10>(ctx, trace_load);
#if HTRACE_KIND
    if (pred) ++ctx.trace_stage;
#endif''',1)
p.write_text(s)
print(dst)

p=dst/'humming/scheduler.cuh';s=p.read_text()
s=s.replace('  bool get_next_block() {', '  bool get_next_block() {\n    auto trace_sched = htrace_begin<13>(ctx);',1)
s=s.replace('    return has_next_block;', '    htrace_end<13>(ctx, trace_sched);\n    return has_next_block;',1)
p.write_text(s)

p=dst/'humming/mma/wgmma.cuh';s=p.read_text()
s=s.replace('  uint32_t m_scale_offset = 0;', '  uint32_t m_scale_offset = 0;\n#if HTRACE_KIND == 15 || HTRACE_KIND == 16\n  uint32_t trace_mma_lifetime = 0;\n#endif',1)
needle='        if constexpr (Ctx::kUseWgmmaSs) {'
replacement='#if HTRACE_KIND == 15\n        if (k == 0 && j == 0) trace_mma_lifetime = htrace_begin<15>(ctx);\n#elif HTRACE_KIND == 16\n        if (k == kRunKLoop - 1 && j == kNumIters - 1) trace_mma_lifetime = htrace_begin<16>(ctx);\n#endif\n'+needle
assert needle in s;s=s.replace(needle,replacement,1)
s=s.replace('    wgmma_wait<0>();', '    wgmma_wait<0>();\n#if HTRACE_KIND == 15\n    htrace_end<15>(ctx, trace_mma_lifetime);\n#elif HTRACE_KIND == 16\n    htrace_end<16>(ctx, trace_mma_lifetime);\n#endif',1)
p.write_text(s)

p=dst/'humming/utils/context.cuh';s=p.read_text();s=s.replace('  uint32_t trace_stage = 0;', '  uint32_t trace_stage = 0;\n#if HTRACE_KIND == 20 || HTRACE_KIND == 21\n  uint32_t trace_times[8];\n#endif',1);p.write_text(s)
p=dst/'humming/utils/stage_trace.cuh';s=p.read_text()
s=s.replace('  uint32_t stamp = 0;', '  uint32_t stamp = 0;\n  if constexpr ((HTRACE_KIND == 20 && Kind == 1) || (HTRACE_KIND == 21 && Kind == 7)) {\n    if (htrace_enabled(ctx)) asm volatile("mov.u32 %0, %%clock;" : "=r"(ctx.trace_times[0]) :: "memory");\n  }\n  if constexpr (HTRACE_KIND == 21 && Kind == 10) {\n    if (htrace_enabled(ctx)) asm volatile("mov.u32 %0, %%clock;" : "=r"(ctx.trace_times[2]) :: "memory");\n  }',1)
needle='template<int Kind, class Ctx> CUDA_INLINE void htrace_end(Ctx &ctx, uint32_t begin) {'
insert='\n  if constexpr (HTRACE_KIND == 20 || HTRACE_KIND == 21) {\n    constexpr int index = HTRACE_KIND == 20 ? (Kind == 4 ? 1 : Kind == 2 ? 2 : Kind == 3 ? 3 : Kind == 5 ? 4 : Kind == 6 ? 5 : Kind == 1 ? 6 : -1) : (Kind == 7 ? 1 : Kind == 10 ? 3 : -1);\n    if constexpr (index >= 0) {\n      if (htrace_enabled(ctx)) {\n        asm volatile("mov.u32 %0, %%clock;" : "=r"(ctx.trace_times[index]) :: "memory");\n        if constexpr ((HTRACE_KIND == 20 && Kind == 1) || (HTRACE_KIND == 21 && Kind == 10)) {\n          uint32_t offset = (((blockIdx.x * 3 + threadIdx.x / 128) * 4 + (ctx.trace_tile / 16 - 1)) * 32 + ctx.trace_stage) * 8;\n          asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(ctx.params.locks + offset), "r"(ctx.trace_times[0]), "r"(ctx.trace_times[1]), "r"(ctx.trace_times[2]), "r"(ctx.trace_times[3]) : "memory");\n          if constexpr (HTRACE_KIND == 20)\n            asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(ctx.params.locks + offset + 4), "r"(ctx.trace_times[4]), "r"(ctx.trace_times[5]), "r"(ctx.trace_times[6]), "r"(ctx.trace_times[6]) : "memory");\n        }\n      }\n    }\n  }\n'
s=s.replace(needle,needle+insert,1);p.write_text(s)

# The interval after wait_group<0> until the next group's first QGMMA has
# no outstanding WGMMA in this consumer warpgroup. Log only at its end.
p=dst/'humming/mma/wgmma.cuh';s=p.read_text()
s=s.replace('  uint32_t m_scale_offset = 0;', '  uint32_t m_scale_offset = 0;\n#if HTRACE_KIND == 17\n  uint32_t trace_no_mma = 0;\n#endif',1)
needle='        if constexpr (Ctx::kUseWgmmaSs) {'
s=s.replace(needle,'#if HTRACE_KIND == 17\n        if (k == 0 && j == 0) htrace_end<17>(ctx, trace_no_mma);\n#endif\n'+needle,1)
s=s.replace('    wgmma_wait<0>();','    wgmma_wait<0>();\n#if HTRACE_KIND == 17\n    trace_no_mma = htrace_begin<17>(ctx);\n#endif',1)
p.write_text(s)
import json
cfg=json.loads((root/'harness/retained.json').read_text())[0]
gap=dict(cfg,name='mma_gap',include_root=str(dst),extra_flags=['-DHTRACE_KIND=17'],trace_kind=17)
(root/'harness/mma_gap.json').write_text(json.dumps([gap],indent=2))
(root/'harness/gap_compare.json').write_text(json.dumps([cfg,gap],indent=2))
