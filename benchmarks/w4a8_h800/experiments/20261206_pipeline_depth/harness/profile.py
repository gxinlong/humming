import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

work = Path('/gxl-workspace/humming_overlap_followup_20261206')
p = argparse.ArgumentParser()
p.add_argument('--configs', type=Path, required=True)
p.add_argument('--names', nargs='+', required=True)
p.add_argument('--tag', required=True)
args = p.parse_args()
configs = {c['name']: c for c in json.loads(args.configs.read_text())}
metrics = [
    'gpu__time_duration.sum', 'sm__cycles_elapsed.avg', 'sm__cycles_elapsed.avg.per_second',
    'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed',
    'dram__cycles_active.avg.pct_of_peak_sustained_elapsed', 'dram__bytes_read.sum', 'dram__bytes_write.sum',
    'smsp__issue_active.avg.per_cycle_active', 'smsp__warps_eligible.avg.per_cycle_active',
    'smsp__inst_executed.sum', 'smsp__sass_inst_executed_op_local_ld.sum',
    'smsp__sass_inst_executed_op_local_st.sum', 'launch__registers_per_thread', 'launch__shared_mem_per_block',
]
sys.path.insert(0, '/opt/nvidia/nsight-compute/2025.2.1/extras/python')
import ncu_report

summary = []
for name in args.names:
    out = work / 'profile' / (args.tag + '_' + name)
    assert not out.exists()
    out.mkdir(parents=True)
    cfg = out / 'config.json'
    cfg.write_text(json.dumps([configs[name]], indent=2) + '\n')
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0', 'HUMMING_NCU_RANGE': '1'}
    cmd = ['/opt/nvidia/nsight-compute/2025.2.1/ncu', '--set', 'none', '--metrics', ','.join(metrics),
           '--clock-control', 'base', '--profile-from-start', 'off', '--kernel-name', 'regex:humming',
           '--launch-count', '1', '-o', str(out / 'kernel'), sys.executable, '-u', str(work / 'harness/bench_stage.py'),
           '--ncu', '--configs', str(cfg), '--output', str(out / 'metadata.json')]
    (out / 'command.json').write_text(json.dumps(cmd, indent=2) + '\n')
    with (out / 'collect.log').open('w') as f:
        result = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'NCU failed for {name}: {out}/collect.log')
    report = ncu_report.load_report(str(out / 'kernel.ncu-rep'))
    action = report.range_by_idx(0).action_by_idx(0)
    values = {}
    for metric in metrics:
        try:
            values[metric] = action[metric].as_double()
        except Exception:
            pass
    (out / 'metrics.json').write_text(json.dumps(values, indent=2) + '\n')
    summary.append(dict(name=name, profile=str(out), metrics=values))
    (work / 'results' / (args.tag + '_ncu.json')).write_text(json.dumps(summary, indent=2) + '\n')
    print(name, json.dumps(values), flush=True)
