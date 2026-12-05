import json
from pathlib import Path

work = Path('/gxl-workspace/humming_overlap_followup_20261206')
control = json.loads((work / 'harness/control.json').read_text())[0]
prior = {x['name']: x for x in json.loads((work / 'harness/dual64.json').read_text())}
release = {x['name']: x for x in json.loads((work / 'harness/release.json').read_text())}
configs = [control, prior['single64_s4'], prior['dual64_plain_r10_s4']]
for depth in [6, 8, 9, 10]:
    configs.append(dict(control, name=f'single96_s{depth}', tune={**control['tune'], 'num_stages': depth}))
for depth in [8, 9]:
    base = release['release_prefetch_first']
    configs.append(dict(base, name=f'release96_s{depth}', tune={**base['tune'], 'num_stages': depth}))
for depth in [6, 8, 10, 12, 13]:
    for name in ['single64_s4', 'dual64_plain_r10_s4']:
        base = prior[name]
        configs.append(dict(base, name=name[:-1] + str(depth), tune={**base['tune'], 'num_stages': depth}))
(work / 'harness/depth.json').write_text(json.dumps(configs, indent=2) + '\n')
