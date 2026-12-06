import collections
import json
import re
import statistics
from pathlib import Path

work = Path('/gxl-workspace/humming_dual_audit_20261206')
profiles = {}
keys = ['smsp__inst_executed.sum', 'smsp__inst_issued.sum', 'smsp__cycles_active.sum',
        'smsp__issue_active.avg.per_cycle_active', 'smsp__warps_eligible.avg.per_cycle_active',
        'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed',
        'dram__cycles_active.avg.pct_of_peak_sustained_elapsed', 'dram__bytes_read.sum',
        'dram__bytes_write.sum', 'smsp__sass_inst_executed_op_local_ld.sum',
        'smsp__sass_inst_executed_op_local_st.sum']
for p in sorted((work / 'profile').iterdir()):
    if not (p / 'instruction_mix.json').exists():
        continue
    metrics = json.loads((p / 'metrics.json').read_text())
    mix = json.loads((p / 'instruction_mix.json').read_text())
    rows = json.loads((p / 'per_pc.json').read_text())
    total_samples = sum(v for k,v in mix['stalls'].items() if not k.endswith('_not_issued'))
    idle_samples = sum(v for k,v in mix['stalls'].items() if k.endswith('_not_issued'))
    top = {}
    for kind in ['long_scoreboard_not_issued', 'wait_not_issued', 'math_pipe_throttle_not_issued', 'dispatch_stall_not_issued']:
        top[kind] = [{k:r[k] for k in ['offset','sass',kind]} for r in sorted(rows, key=lambda r:r.get(kind,0), reverse=True)[:8]]
    row = dict(metrics={k:metrics.get(k) for k in keys}, dynamic_instructions=mix['dynamic_instructions'],
               stalls=mix['stalls'], total_samples=total_samples, idle_samples=idle_samples,
               top=top)
    profiles[p.name] = row
    print(p.name, {k:metrics.get(k,{}).get('value') for k in keys[:7]})
    print('idle sample percentages', {k:round(100*v/total_samples,3) for k,v in mix['stalls'].items() if k.endswith('_not_issued') and v})
(work / 'analysis/unroll_summary.json').write_text(json.dumps(profiles, indent=2))
for p in (work / 'results').glob('*paired.json'):
    data=json.loads(p.read_text())
    print(p.name)
    for c in data['candidates']:
        print(c['name'], 'paired_us', statistics.mean(c['paired_times_us']) if c.get('paired_times_us') else None,
              c.get('check'), c.get('error'))
