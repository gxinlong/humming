import json
import shutil
import subprocess
from pathlib import Path

work = Path('/gxl-workspace/humming_dual_audit_20261206')
configs = json.loads((work / 'harness/audit.json').read_text())
single = next(c for c in configs if c['name'] == 'single64_s4')
dst = work / 'single64_full/include'
if not dst.exists():
    shutil.copytree(single['include_root'], dst)
else:
    assert (dst / 'humming/kernel/humming_ws.cuh').read_bytes() == (Path(single['include_root']) / 'humming/kernel/humming_ws.cuh').read_bytes()
p = dst / 'humming/kernel/humming_ws.cuh'
text = p.read_text()
needle = '      for (uint32_t cycle_id = 0; cycle_id < num_full_stage_cycles; cycle_id++) {'
assert text.count(needle) == 2  # Producer first; modify only the consumer.
head, match, tail = text.rpartition(needle)
p.write_text(head + '      #pragma unroll\n' + match + tail)
new = dict(single, name='single64_full_s4', include_root=str(dst))
configs.insert(1, new)
(work / 'harness/unroll.json').write_text(json.dumps(configs, indent=2))
(work / 'harness/unroll_compile.json').write_text(json.dumps([new], indent=2))
parent = subprocess.check_output(['git', '-C', '/gxl-workspace/github/humming', 'rev-parse', 'HEAD'], text=True).strip()
(work / 'docs/unroll_plan.md').write_text('''# Matched unrolling control

Parent: ''' + parent + '''

Change only the single-partial consumer outer cycle loop to `#pragma unroll`.
Keep CTA 64x128x128, four stages, one stream, no tile changes. Expected SASS:
128 static QGMMA instructions and 32 wait groups instead of a four-group loop;
constant group/phase/descriptor simplification without changing partial count.
Gate on no local spills, then full original-output bitwise check and five
alternating paired graph blocks. Compare original single, unrolled single,
existing unrolled dual plain and unrolled dual slab. Profile matched controls.
No promotion unless performance improves over the retained 96-wide eight-stage
configuration, which is outside this diagnostic comparison.
''')
print(new['name'], parent)
