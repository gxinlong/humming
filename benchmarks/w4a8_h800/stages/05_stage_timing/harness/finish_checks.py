import json,os,sys,time,subprocess
from pathlib import Path
root=Path('/gxl-workspace/humming_stage_20261205');os.chdir(root)
os.environ.update(CUDA_VISIBLE_DEVICES='0',PYTHONPATH='/gxl-workspace/humming_fixedtile_20261205/base',HUMMING_CACHE_DIR=str(root/'cache'),HUMMING_LINEINFO='1')
uuid='GPU-0d751894-d656-ec9a-8dbd-6c27da830c5a'
def idle():
 while uuid in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True):time.sleep(5)
def call(cmd,out):
 idle()
 with open(out,'w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
 print(out,r.returncode,flush=True);return r.returncode
for i in range(1,5):
 p=f'results/gap_clean_{i}'
 if Path(p+'.json').exists():continue
 if not call([sys.executable,'-u','harness/bench_stage.py','--mode','paired','--configs','harness/gap_compare.json','--reference','/gxl-workspace/humming_h800_20261205/results/reference_20261203.pt','--require-bitwise','--rounds','3','--output',p+'.json'],p+'.log'):break
else:raise RuntimeError('No clean gap run')
subprocess.run([sys.executable,'-u','harness/profile_pairs.py','mma_gap'],check=True)
original=json.loads((root/'harness/original_final.json').read_text())[0]
legacy=json.loads((root/'harness/legacy_output_final.json').read_text())[0]
(root/'harness/correctness_final.json').write_text(json.dumps([original,legacy],indent=2))
for tag,seed,fixture in [('seed_20261204','20261204',None),('seed_20261205','20261205',None),('boundary','20261205','/gxl-workspace/humming_fixedtile_20261205/harness/fixture_boundaries.json')]:
 cmd=[sys.executable,'-u','harness/bench_stage.py','--configs','harness/correctness_final.json','--seed',seed,'--require-bitwise','--smoke','--output',f'results/check_{tag}.json']
 if fixture:cmd+=['--fixture',fixture]
 assert not call(cmd,f'results/check_{tag}.log')
for tool in ['memcheck','synccheck']:
 cmd=['/usr/local/cuda-12.9/bin/compute-sanitizer','--tool',tool,'--error-exitcode','99','--kernel-name','kns=humming']
 if tool=='synccheck':cmd+=['--num-cuda-barriers','1024']
 cmd += [sys.executable,'-u','harness/bench_stage.py','--configs','harness/correctness_final.json','--require-bitwise','--smoke','--fixture','/gxl-workspace/humming_fixedtile_20261205/harness/fixture_boundaries.json','--output',f'results/check_{tool}.json']
 assert not call(cmd,f'results/check_{tool}.log')
