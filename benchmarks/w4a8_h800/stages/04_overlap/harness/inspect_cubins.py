import json,subprocess,collections,sys
from pathlib import Path
out=[]
for filename in sys.argv[1:]:
 for c in json.load(open(filename))['candidates']:
  if not c.get('cubin'):continue
  cubin=c['cubin'];dis=json.loads(subprocess.check_output(['/usr/local/cuda-12.9/bin/nvdisasm','-json',cubin],text=True))[1][0]['sass-instructions']
  counts=collections.Counter(x.get('opcode') for x in dis)
  resources=subprocess.check_output(['/usr/local/cuda-12.9/bin/cuobjdump','-res-usage',cubin],text=True).strip().splitlines()[-1]
  q=[i for i,x in enumerate(dis) if x.get('opcode','').startswith('QGMMA')]
  data={'name':c['name'],'cubin':cubin,'sha256':c['cubin_sha256'],'resources':resources,'instructions':len(dis),'counts':dict(counts),'qgmma_spacing_histogram':dict(collections.Counter(b-a for a,b in zip(q,q[1:])))}
  out.append(data)
  print(c['name'],resources,'static_instructions',len(dis),'LDS/STL',counts.get('LDL',0),counts.get('STL',0),'QGMMA spacings',data['qgmma_spacing_histogram'])
Path('analysis/cubin_resources.json').write_text(json.dumps(out,indent=2))
