import json
import shutil
from pathlib import Path

work = Path('/gxl-workspace/humming_overlap_followup_20261206')
control = json.loads((work / 'harness/control.json').read_text())[0]
single = work / 'single64/include'
shutil.copytree(work / 'base/include', single)
p = single / 'humming/mma/wgmma.cuh'
s = p.read_text().replace('BlockShape::M == 96 && BlockShape::N == 128',
                          '(BlockShape::M == 96 || BlockShape::M == 64) && BlockShape::N == 128')
p.write_text(s)
tune64 = {**control['tune'], 'block_shape': [64, 128, 128], 'warp_shape': [64, 16, 128]}
configs = [control, dict(control, name='single64_s4', include_root=str(single), tune=tune64)]
for kind, source in [
    ('plain', '/gxl-workspace/humming_fixedtile_20261205/imad_dual/humming/include'),
    ('slab', '/gxl-workspace/humming_dispatch_20261205/dual_slab/humming/include'),
]:
    dst = work / ('dual64_' + kind) / 'include'
    shutil.copytree(work / 'base/include', dst)
    for header in ['mma/wgmma.cuh', 'arith/mainloop_arith.cuh', 'kernel/humming_ws.cuh']:
        shutil.copy2(Path(source) / 'humming' / header, dst / 'humming' / header)
    for level in [10, 0]:
        configs.append(dict(control, name=f'dual64_{kind}_r{level}_s4', include_root=str(dst),
                            tune=tune64, register_usage_level=level))
    if kind == 'plain':
        configs.append(dict(control, name='dual96_plain_r0_s4', include_root=str(dst),
                            register_usage_level=0))
(work / 'harness/dual64.json').write_text(json.dumps(configs, indent=2) + '\n')
