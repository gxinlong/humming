import argparse
import collections
import json
import os
import re
import subprocess
import sys
from pathlib import Path

work = Path('/gxl-workspace/humming_dual_audit_20261206')
sys.path[:0] = ['/opt/nvidia/nsight-compute/2025.2.1/extras/python', str(work / 'harness/ncu_helpers')]
import ncu_report
from ncu_utils import metric_value_at

p = argparse.ArgumentParser()
p.add_argument('--configs', type=Path, default=work / 'harness/audit.json')
p.add_argument('--names', nargs='+', required=True)
p.add_argument('--tag', default='audit')
args = p.parse_args()
configs = {c['name']: c for c in json.loads(args.configs.read_text())}

for name in args.names:
    out = work / 'profile' / (args.tag + '_' + name)
    assert not out.exists()
    out.mkdir()
    (out / 'config.json').write_text(json.dumps([configs[name]], indent=2))
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0', 'HUMMING_NCU_RANGE': '1'}
    cmd = ['/opt/nvidia/nsight-compute/2025.2.1/ncu', '--set', 'full',
           '--clock-control', 'base', '--profile-from-start', 'off', '--kernel-name', 'regex:humming',
           '--launch-count', '1', '-o', str(out / 'kernel'), sys.executable, '-u', str(work / 'harness/bench_stage.py'),
           '--ncu', '--configs', str(out / 'config.json'), '--output', str(out / 'metadata.json')]
    (out / 'command.json').write_text(json.dumps(cmd, indent=2))
    with (out / 'collect.log').open('w') as f:
        result = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'NCU failed: {out}/collect.log')
    report = ncu_report.load_report(str(out / 'kernel.ncu-rep'))
    action = report.range_by_idx(0).action_by_idx(0)
    metrics = {}
    for key in action.metric_names():
        try:
            metrics[key] = {'value': action[key].as_double(), 'unit': action[key].unit()}
        except Exception:
            pass
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    pcdata = collections.defaultdict(dict)
    keys = ['inst_executed'] + [k for k in action.metric_names() if k.startswith('smsp__pcsamp_warps_issue_stalled_')]
    for key in keys:
        metric = action[key]
        pcs = metric.correlation_ids()
        for i in range(metric.num_instances()):
            pcdata[pcs.as_uint64(i)][key.removeprefix('smsp__pcsamp_warps_issue_stalled_')] = metric_value_at(metric, i)
    base = min(pcdata)
    counts = collections.Counter()
    stalls = collections.Counter()
    op_stalls = collections.defaultdict(collections.Counter)
    rows = []
    for pc, values in sorted(pcdata.items()):
        sass = action.sass_by_pc(pc).strip()
        opcode = re.sub(r'^@!?\w+\s+', '', sass).split()[0]
        counts[opcode] += values.get('inst_executed', 0)
        for key, value in values.items():
            if key != 'inst_executed':
                stalls[key] += value
                op_stalls[opcode][key] += value
        try:
            src = action.source_info(pc)
            source = f'{src.file_name()}:{src.line()}'
        except Exception:
            source = ''
        rows.append(dict(offset=hex(pc-base), pc=hex(pc), sass=sass, source=source, **values))
    (out / 'per_pc.json').write_text(json.dumps(rows, indent=2))
    summary = dict(dynamic_instructions=dict(counts), stalls=dict(stalls), opcode_stalls={k: dict(v) for k,v in op_stalls.items()})
    (out / 'instruction_mix.json').write_text(json.dumps(summary, indent=2))
    print(name, 'instructions', sum(counts.values()), flush=True)
    print('stalls', json.dumps(dict(stalls)), flush=True)
    for key in ['smsp__issue_active.avg.per_cycle_active', 'smsp__warps_eligible.avg.per_cycle_active', 'smsp__cycles_active.sum']:
        print(key, metrics.get(key), flush=True)
