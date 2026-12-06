import json
import shutil
import subprocess
from pathlib import Path

work = Path('/gxl-workspace/humming_dual_audit_20261206')
configs = json.loads((work / 'harness/unroll.json').read_text())
dual = next(c for c in configs if c['name'] == 'dual64_slab_r10_s4')
dst = work / 'dual64_k32_groups/include'
shutil.copytree(dual['include_root'], dst)
p = dst / 'humming/mma/wgmma.cuh'
text = p.read_text()
needle = '''      }
    }

    wgmma_commit();
  }

  CUDA_INLINE
  void wait_and_promote'''
replacement = '''      }
      if constexpr (kDualGroupPipeline) wgmma_commit();
    }

    if constexpr (!kDualGroupPipeline) wgmma_commit();
  }

  CUDA_INLINE
  void wait_and_promote'''
assert text.count(needle) == 1
text = text.replace(needle, replacement)
needle = '    wgmma_wait<kPendingGroups>();'
assert text.count(needle) == 1
text = text.replace(needle, '''    // Each partial consists of four explicitly committed K32 groups.
    // Retain all of the newer partial while retiring the preceding partial.
    wgmma_wait<kPendingGroups * kNumKSlabs>();''')
p.write_text(text)
new = dict(dual, name='dual64_k32_groups_s4', include_root=str(dst))
configs.append(new)
(work / 'harness/groups.json').write_text(json.dumps(configs, indent=2))
(work / 'harness/groups_compile.json').write_text(json.dumps([new], indent=2))
parent = subprocess.check_output(['git', '-C', '/gxl-workspace/github/humming', 'rev-parse', 'HEAD'], text=True).strip()
(work / 'docs/groups_plan.md').write_text('''# Explicit K32 asynchronous groups

Parent: ''' + parent + '''

Hypothesis: per-slab fences result in finer hardware batches than the original
K128 source group. Explicitly commit each K32 and wait pending<=4 to retain a
whole newer partial. Maximum committed in-flight groups is eight, with four
retired before the older accumulator, scale or operand buffer is reused. Drain
with wait0. Preserve final accumulation order, tile, ring depth, threads and
the existing two partial and operand buffers. No binary patching.

Gate: compare exact SASS, register allocation, spill and wait instructions;
require original full-output bitwise equality before interpreting timing.
Compare five alternating graph blocks against frozen single, single-unrolled,
dual-plain and dual-slab. Profile with the same NCU full-set collection.
Do not promote beyond the current best configuration without matched validation.
''')
print(new['name'], parent)
