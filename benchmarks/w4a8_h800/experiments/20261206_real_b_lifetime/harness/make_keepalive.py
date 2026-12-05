import json
import shutil
from pathlib import Path

work = Path('/gxl-workspace/humming_overlap_followup_20261206')
control = json.loads((work / 'harness/control.json').read_text())[0]
dst = work / 'postwait_keepalive/include'
shutil.copytree(work / 'pingpong_b/include', dst)
p = dst / 'humming/mma/wgmma.cuh'
s = p.read_text()
start = s.index('  template <uint32_t kBuffer, bool kHasNext>')
end = s.index('  template <uint32_t kBuffer>\n  CUDA_INLINE void promote_single()', start)
old = [f'regs_b[kBuffer][0][{k}][{r}]' for k in range(4) for r in range(4)]
next_regs = [f'regs_b[1-kBuffer][0][0][{r}]' for r in range(4)]
ptx = ['{ .reg .b32 hold;', 'wgmma.wait_group.sync.aligned 0;']
for r in range(4):
    ptx += [f'or.b32 hold, %{4+r}, %{8+r};', f'or.b32 hold, hold, %{12+r};',
            f'or.b32 hold, hold, %{16+r};', 'and.b32 hold, hold, 0x70707070;',
            f'or.b32 %{r}, %{r}, hold;']
ptx += ['}']
outputs = ', '.join(f'"+r"({x})' for x in next_regs)
inputs = ', '.join(f'"r"({x})' for x in old)
method = '''  template <uint32_t kBuffer, bool kHasNext>
  CUDA_INLINE void complete_single() {
    static_assert(kSlabPipeline && ElementQB::kBits == 4 && !Ctx::kHasZeroPoint);
    if constexpr (kHasNext) {
      // Normalized UInt4 FP8 bytes have no bits 4..6. Read current operands
      // only after completion and merge those known-zero bits into next B.
      // This gives ptxas a real use, unlike an empty operand fence.
      asm volatile("''' + ' '.join(ptx) + '" : ' + outputs + ' : ' + inputs + ''' : "memory");
    } else wgmma_wait<0>();
    fence_accumulators(0);
    PRAGMA_UNROLL
    for (uint32_t r = 0; r < sizeof(regs_b[0]) / sizeof(uint32_t); r++)
      warpgroup_fence_operand(reinterpret_cast<uint32_t *>(regs_b[kBuffer])[r]);
  }

'''
s = s[:start] + method + s[end:]
p.write_text(s)
configs = [control] + [dict(control, name=f'postwait_keepalive_r{level}', include_root=str(dst),
                          register_usage_level=level) for level in [10, 0]]
(work / 'harness/keepalive.json').write_text(json.dumps(configs, indent=2) + '\n')
