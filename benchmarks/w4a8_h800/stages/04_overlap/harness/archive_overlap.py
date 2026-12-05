from pathlib import Path
import json,hashlib,shutil,subprocess
root=Path.cwd();out=root/'artifacts/cubins';out.mkdir(parents=True,exist_ok=True);manifest=[];seen=set()
files=list((root/'results').glob('*.json'))+list((root/'profile').glob('*/harness/*metadata.json'))+list((root/'profile').glob('*/metadata.json'))
for file in files:
 try:cs=json.load(open(file)).get('candidates',[])
 except (ValueError,AttributeError):continue
 for c in cs:
  if not c.get('cubin'):continue
  src=Path(c['cubin']);digest=c['cubin_sha256']
  if not src.exists():continue
  assert hashlib.sha256(src.read_bytes()).hexdigest()==digest
  name=c['name']+'_'+digest[:12];dest=out/(name+'.cubin')
  if digest not in seen:
   shutil.copy2(src,dest)
   with dest.with_suffix('.sass').open('w') as f:subprocess.run(['/usr/local/cuda-12.9/bin/nvdisasm','-hex','-c',str(dest)],stdout=f,check=True)
   seen.add(digest)
  manifest.append(dict(name=c['name'],sha256=digest,source=str(src),metadata=str(file.relative_to(root)),diagnostic_only=c.get('diagnostic_only',False),check=c.get('check'),error=c.get('error')))
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('archived',len(seen),'unique cubins')
