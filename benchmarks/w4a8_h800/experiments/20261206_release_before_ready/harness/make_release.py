import json
import shutil
from pathlib import Path

work = Path('/gxl-workspace/humming_overlap_followup_20261206')
control = json.loads((work / 'harness/control.json').read_text())[0]
configs = [control]
for promote_first in [False, True]:
    name = 'release_promote_first' if promote_first else 'release_prefetch_first'
    dst = work / name / 'include'
    shutil.copytree(work / 'base/include', dst)
    p = dst / 'humming/mma/wgmma.cuh'
    s = p.read_text()
    begin = s.index('  CUDA_INLINE\n  void wait_and_promote(')
    split = s.index('    if constexpr (Ctx::kWgmmaUseLateAS)', begin)
    end = s.index('  CUDA_INLINE void run(', split)
    prefix = s[begin:split]
    defs = prefix[prefix.index('    constexpr uint32_t kNumIters'):prefix.index('    wgmma_wait<0>();')]
    first = prefix.replace('void wait_and_promote(', 'void wait_current(') + '  }\n\n'
    second = '  CUDA_INLINE void promote_current(uint32_t stage_id, uint32_t iter_id) {\n' + defs + s[split:end]
    wrapper = '''  CUDA_INLINE void wait_and_promote(uint32_t stage_id, uint32_t iter_id) {
    wait_current(stage_id, iter_id);
    promote_current(stage_id, iter_id);
  }

'''
    s = s[:begin] + first + second + wrapper + s[end:]
    p.write_text(s)
    p = dst / 'humming/kernel/humming_ws.cuh'
    s = p.read_text()
    marker = '        // Keep register operands live until wait_and_promote while prefetching'
    # Insert the guarded experiment at the stage level, preserving baseline loop unrolling.
    begin = s.index('        PRAGMA_UNROLL\n        for (uint32_t warp_iter_id', s.index('auto consume_stage'))
    end = s.index('\n      };', begin)
    original = s[begin:end]
    promote = '          mma.promote_current(stage_id, 0);\n'
    custom = '''        if constexpr (MMA::kSlabPipeline) {
          mma.issue(stage_id, 0);
          mma.wait_current(stage_id, 0);
          consumer.arrive(stage_id);
'''
    if promote_first:
        custom += promote
    custom += '''          const bool has_next = slice_iter + 1 < num_slice_iters;
          if (has_next) {
            // arrive already advanced ring_stage: wait for the current ring
            // slot, not ConsumerPipeline's default next-slot query.
            consumer.template wait_stage<true>((stage_id + 1) % kNumStages);
            s2r_pipe.load_stage_iter_data(stage_id, 1);
          }
'''
    if not promote_first:
        custom += promote
    custom += '''          if (has_next) {
            s2r_pipe.load_stage_iter_scales(stage_id, 1);
            mma.transform_b(0, 0);
          }
        } else {
''' + original + '\n        }'
    s = s[:begin] + custom + s[end:]
    p.write_text(s)
    configs.append(dict(control, name=name, include_root=str(dst)))
(work / 'harness/release.json').write_text(json.dumps(configs, indent=2) + '\n')
