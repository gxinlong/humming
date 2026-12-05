import json,shutil
from pathlib import Path
root=Path('/gxl-workspace/humming_stage_20261205');src=root/'b_prefetch_1/include';dst=root/'b_prefetch_forced/include';shutil.copytree(src,dst,dirs_exist_ok=True)
p=dst/'humming/mma/wgmma.cuh';s=p.read_text();s=s.replace('void wait_and_promote(uint32_t stage_id, uint32_t iter_id) {','void wait_and_promote(uint32_t stage_id, uint32_t iter_id, bool has_prefetch = false) {',1)
needle='    wgmma_wait<0>();'
replacement='''    if (has_prefetch) {
      // Every converted byte is 0x00..0x07 or 0x81..0x88, so their OR cannot
      // equal 0xffffffff. The always-true runtime predicate makes the wait
      // depend on all four next-slab registers, preventing conversion sinking.
      static_assert(kSlabPipeline && ElementQB::kBits == 4 && !Ctx::kHasZeroPoint);
      uint32_t ready = regs_b[1][0][0][0] | regs_b[1][0][0][1] | regs_b[1][0][0][2] | regs_b[1][0][0][3];
      asm volatile("{ .reg .pred p; setp.ne.u32 p, %0, 0xffffffff; @p wgmma.wait_group.sync.aligned 0; }" :: "r"(ready) : "memory");
    } else {
      wgmma_wait<0>();
    }'''
assert needle in s;s=s.replace(needle,replacement,1);p.write_text(s)
p=dst/'humming/kernel/humming_ws.cuh';s=p.read_text();s=s.replace('mma.wait_and_promote(stage_id, warp_iter_id);','mma.wait_and_promote(stage_id, warp_iter_id, has_next_fragment);',1);p.write_text(s)
cs=json.loads((root/'harness/legacy_output_final.json').read_text());b=json.loads((root/'harness/b_prefetch_1_final.json').read_text())[0]
cs+=[b,dict(b,name='b_prefetch_forced',include_root=str(dst))]
(root/'harness/forced_prefetch.json').write_text(json.dumps(cs,indent=2))
