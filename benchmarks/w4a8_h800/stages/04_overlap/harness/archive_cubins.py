from pathlib import Path
import json,hashlib,shutil,subprocess
p=Path.cwd();out=p/'artifacts/cubins';out.mkdir(parents=True,exist_ok=True);manifest=[]
for tag in ['slab_current','dual_native','dual_wait0','dual_reuse_all']:
 c=json.load(open(p/'profile'/(tag+'_control')/'harness/source_metadata.json'))['candidates'][0];src=Path(c['cubin']);assert hashlib.sha256(src.read_bytes()).hexdigest()==c['cubin_sha256']
 dest=out/(tag+'.cubin');shutil.copy2(src,dest)
 with dest.with_suffix('.sass').open('w') as f:subprocess.run(['/usr/local/cuda-12.9/bin/nvdisasm','-hex','-c',str(dest)],stdout=f,check=True)
 manifest.append({'name':tag,'source':str(src),'sha256':c['cubin_sha256']})
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
