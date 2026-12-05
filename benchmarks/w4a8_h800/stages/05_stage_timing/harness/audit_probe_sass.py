import json,subprocess,collections
from pathlib import Path
root=Path('/gxl-workspace/humming_stage_20261205')
out={}
for p in sorted((root/'profile').glob('pairs_clock_*')):
 if not (p/'analysis/metrics.json').exists():continue
 c=json.loads((p/'harness/metadata.json').read_text())['candidates'][0]
 name=c['name'];binary=c['cubin']
 raw=subprocess.check_output(['/usr/local/cuda-12.9/bin/nvdisasm','-json',binary],text=True)
 ins=json.loads(raw)[1][0]['sass-instructions']
 clocks=[i for i,r in enumerate(ins) if 'CLOCK' in str(r)]
 contexts=[]
 for j in range(0,len(clocks)-1,2):
  a,b=clocks[j:j+2]
  contexts.append({'first_instruction':a,'second_instruction':b,'opcode_counts':dict(collections.Counter(r.get('opcode') for r in ins[a:b+1])), 'instructions':ins[max(0,a-5):b+6]})
 resources=subprocess.check_output(['/usr/local/cuda-12.9/bin/cuobjdump','-res-usage',binary],text=True).strip().splitlines()[-1]
 out[name]={'cubin':binary,'resources':resources,'clock_instructions':clocks,'windows':contexts}
 print(name, resources,[(x['first_instruction'],x['second_instruction'],x['opcode_counts']) for x in contexts[:1]])
 (p/'analysis/sass.txt').write_text(subprocess.check_output(['/usr/local/cuda-12.9/bin/nvdisasm','-c',binary],text=True))
(root/'analysis/probe_sass_audit.json').write_text(json.dumps(out,indent=2))
