import os,sys,json,time,subprocess
from pathlib import Path
root=Path('/gxl-workspace/humming_stage_20261205');os.chdir(root)
os.environ.update(CUDA_VISIBLE_DEVICES='0',PYTHONPATH='/gxl-workspace/humming_fixedtile_20261205/base',HUMMING_CACHE_DIR=str(root/'cache'),HUMMING_LINEINFO='1',HUMMING_NCU_RANGE='1')
uuid='GPU-0d751894-d656-ec9a-8dbd-6c27da830c5a'
def idle():
 while uuid in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True):time.sleep(5)
for attempt in range(1,6):
 out=root/'results'/f'final_clean_{attempt}'
 if out.with_suffix('.json').exists():continue
 idle()
 cmd=[sys.executable,'-u','harness/bench_stage.py','--mode','paired','--configs','harness/final_compare.json','--reference','/gxl-workspace/humming_h800_20261205/results/reference_20261203.pt','--require-bitwise','--rounds','7','--output',str(out.with_suffix('.json'))]
 with out.with_suffix('.log').open('w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
 print('Final paired',attempt,r.returncode,flush=True)
 if not r.returncode:break
else:raise RuntimeError('No clean paired run')
for tag in ['retained','legacy_output']:
 for attempt in range(1,5):
  p=root/'profile'/f'final_{tag}_{attempt}'
  if p.exists():continue
  for d in ['harness','reports','analysis']:(p/d).mkdir(parents=True)
  ok=True
  for mode in ['full','source']:
   idle()
   opts=['--set','full','--section','PmSampling','--section','PmSampling_WarpStates'] if mode=='full' else ['--set','source','--section','SourceCounters']
   cmd=['/opt/nvidia/nsight-compute/2025.2.1/ncu',*opts,'--clock-control','base','--profile-from-start','off','--kernel-name','regex:humming','--launch-count','1','-o',str(p/'reports'/mode),sys.executable,'-u','harness/bench_stage.py','--ncu','--configs',f'harness/{tag}_final.json','--output',str(p/'harness'/f'{mode}_metadata.json')]
   with (p/f'collect_{mode}.log').open('w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
   print('Profile',tag,attempt,mode,r.returncode,flush=True)
   if r.returncode:ok=False;break
  if ok:
   with (p/'analysis/extract.log').open('w') as f:subprocess.run([sys.executable,'harness/extract_ncu.py',str(p)],stdout=f,stderr=subprocess.STDOUT,check=True)
   break
 else:raise RuntimeError('No clean full profile '+tag)
