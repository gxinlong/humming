import json, os, subprocess, sys, time
from pathlib import Path

root = Path('/gxl-workspace/humming_stage_20261205')
os.chdir(root)
os.environ.update(CUDA_VISIBLE_DEVICES='0', PYTHONPATH='/gxl-workspace/humming_fixedtile_20261205/base', HUMMING_CACHE_DIR=str(root/'cache'), HUMMING_LINEINFO='1', HUMMING_NCU_RANGE='1')
ncu='/opt/nvidia/nsight-compute/2025.2.1/ncu'
for tag in sys.argv[1:]:
    for attempt in range(1,5):
        p=root/'profile'/f'pairs_clock_{tag}_{attempt}'
        if p.exists(): continue
        while 'GPU-0d751894-d656-ec9a-8dbd-6c27da830c5a' in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True):
            time.sleep(5)
        for d in ['reports','analysis','harness']: (p/d).mkdir(parents=True,exist_ok=True)
        cmd=[ncu,'--set','none','--metrics','sm__cycles_elapsed.avg,sm__cycles_elapsed.avg.per_second','--clock-control','base','--profile-from-start','off','--kernel-name','regex:humming','--launch-count','1','-o',str(p/'reports/full'),sys.executable,'-u','harness/bench_stage.py','--ncu','--configs',f'harness/{tag}.json','--output',str(p/'harness/metadata.json')]
        with (p/'collect.log').open('w') as f: res=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
        if res.returncode:
            print('Retry',tag,attempt,'exit',res.returncode,flush=True);continue
        sys.path.insert(0,'/opt/nvidia/nsight-compute/2025.2.1/extras/python')
        import ncu_report
        report=ncu_report.load_report(str(p/'reports/full.ncu-rep'));a=report.range_by_idx(0).action_by_idx(0)
        data={}
        for key in a.metric_names():
            try:data[key]=a[key].as_double()
            except:pass
        (p/'analysis/metrics.json').write_text(json.dumps(data,indent=2))
        print('Collected',tag, 'clock',data.get('sm__cycles_elapsed.avg.per_second'),'cycles',data.get('sm__cycles_elapsed.avg'),flush=True)
        break
    else: raise RuntimeError('No clean collection for '+tag)
