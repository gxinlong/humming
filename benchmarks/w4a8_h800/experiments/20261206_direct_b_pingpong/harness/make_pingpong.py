import json
import shutil
from pathlib import Path

work = Path('/gxl-workspace/humming_overlap_followup_20261206')
control = json.loads((work / 'harness/control.json').read_text())[0]
configs = [control]
for force in [False, True]:
    name = 'pingpong_b_forced' if force else 'pingpong_b'
    dst = work / name / 'include'
    shutil.copytree(work / 'base/include', dst)
    p = dst / 'humming/mma/wgmma.cuh'
    s = p.read_text()
    s = s.replace('  CUDA_INLINE\n  void issue(uint32_t stage_id, uint32_t iter_id) {',
                  '  template <uint32_t kRegisterBuffer = 0>\n  CUDA_INLINE\n  void issue(uint32_t stage_id, uint32_t iter_id) {')
    s = s.replace('    uint32_t buffer_id = iter_id % 2;', '    uint32_t buffer_id = kSlabPipeline ? kRegisterBuffer : iter_id % 2;', 1)
    s = s.replace('        transform_b_range(buffer_id, iter_id, k, k + 1);',
                  '        if (k != 0) transform_b_range(buffer_id, iter_id, k, k + 1);', 1)
    marker = '  CUDA_INLINE\n  void wait_and_promote(uint32_t stage_id, uint32_t iter_id) {'
    wait = 'wgmma_wait<0>();'
    if force:
        wait = '''if constexpr (kHasNext) {
      uint32_t *next = regs_b[1 - kBuffer][0][0];
      asm volatile("{ .reg .b32 ready; .reg .pred p; or.b32 ready, %0, %1; or.b32 ready, ready, %2; or.b32 ready, ready, %3; setp.ne.u32 p, ready, 0xffffffff; @p wgmma.wait_group.sync.aligned 0; }"
          :: "r"(next[0]), "r"(next[1]), "r"(next[2]), "r"(next[3]) : "memory");
    } else wgmma_wait<0>();'''
    methods = '''  template <uint32_t kBuffer, bool kHasNext>
  CUDA_INLINE void complete_single() {
    static_assert(kSlabPipeline);
    ''' + wait + '''
    fence_accumulators(0);
    PRAGMA_UNROLL
    for (uint32_t r = 0; r < sizeof(regs_b[0]) / sizeof(uint32_t); r++)
      warpgroup_fence_operand(reinterpret_cast<uint32_t *>(regs_b[kBuffer])[r]);
  }

  template <uint32_t kBuffer>
  CUDA_INLINE void promote_single() {
    PRAGMA_UNROLL
    for (uint32_t slab = 0; slab < kNumKSlabs; slab++)
      arith.may_apply_as_and_bs_on_wgmma_c(regs_c_as_ptr(), 0, slab, kBuffer, 0);
  }

'''
    assert marker in s
    s = s.replace(marker, methods + marker, 1)
    p.write_text(s)
    p = dst / 'humming/kernel/humming_ws.cuh'
    s = p.read_text()
    marker = '      auto consume_stage = [&](uint32_t logical_stage_id, uint32_t slice_iter) {'
    custom = '''      if constexpr (MMA::kSlabPipeline) {
        mma.transform_b_range(0, 0, 0, 1);
        auto advance_single = [&](auto current_buffer, auto has_next) {
          constexpr uint32_t kCurrent = decltype(current_buffer)::value;
          constexpr uint32_t kNext = 1 - kCurrent;
          constexpr bool kHasNext = decltype(has_next)::value;
          const uint32_t current_stage = consumer.get_stage_id(0);
          const uint32_t next_stage = (current_stage + 1) % kNumStages;
          mma.template issue<kCurrent>(current_stage, 0);
          if constexpr (kHasNext) {
            consumer.wait_stage(next_stage);
            s2r_pipe.loader_b.load(ctx.smem.stages[next_stage].b, mma.regs_qb_as_ptr(kNext), 0);
            s2r_pipe.loader_bs.load(ctx.smem.stages[next_stage].bs, mainloop_arith.regs_bs_as_ptr(kNext), 0);
            mma.transform_b_range(kNext, 0, 0, 1);
          }
          mma.template complete_single<kCurrent, kHasNext>();
          consumer.arrive(current_stage);
          mma.template promote_single<kCurrent>();
        };
        #pragma unroll 1
        for (uint32_t pair = 0; pair < kStaticSliceIters / 2 - 1; pair++) {
          advance_single(CompileTimeConstant<0>{}, CompileTimeConstant<true>{});
          advance_single(CompileTimeConstant<1>{}, CompileTimeConstant<true>{});
        }
        advance_single(CompileTimeConstant<0>{}, CompileTimeConstant<true>{});
        advance_single(CompileTimeConstant<1>{}, CompileTimeConstant<false>{});
      } else {
'''
    assert marker in s
    s = s.replace(marker, custom + marker, 1)
    marker = '\n\n      consumer.wait_channel();'
    assert marker in s
    s = s.replace(marker, '\n      }' + marker, 1)
    p.write_text(s)
    configs.append(dict(control, name=name, include_root=str(dst)))
(work / 'harness/pingpong_b.json').write_text(json.dumps(configs, indent=2) + '\n')
