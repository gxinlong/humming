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
original=json.loads((root/'harness/original_final.json').read_text())[0]
legacy=json.loads((root/'harness/b_prefetch_1_final.json').read_text())[0]
(root/'harness/correctness_prefetch.json').write_text(json.dumps([original,legacy],indent=2))
for tag,seed,fixture in [('seed_20261204','20261204',None),('seed_20261205','20261205',None),('boundary','20261205','/gxl-workspace/humming_fixedtile_20261205/harness/fixture_boundaries.json')]:
 cmd=[sys.executable,'-u','harness/bench_stage.py','--configs','harness/correctness_prefetch.json','--seed',seed,'--require-bitwise','--smoke','--output',f'results/check_prefetch_{tag}.json']
 if fixture:cmd+=['--fixture',fixture]
 assert not call(cmd,f'results/check_prefetch_{tag}.log')
for tool in ['memcheck','synccheck']:
 cmd=['/usr/local/cuda-12.9/bin/compute-sanitizer','--tool',tool,'--error-exitcode','99','--kernel-name','kns=humming']
 if tool=='synccheck':cmd+=['--num-cuda-barriers','1024']
 cmd += [sys.executable,'-u','harness/bench_stage.py','--configs','harness/correctness_prefetch.json','--require-bitwise','--smoke','--fixture','/gxl-workspace/humming_fixedtile_20261205/harness/fixture_boundaries.json','--output',f'results/check_prefetch_{tool}.json']
 assert not call(cmd,f'results/check_prefetch_{tool}.log')
