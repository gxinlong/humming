import json
import sys
from pathlib import Path

work = Path('/gxl-workspace/humming_dual_audit_20261206')
sys.path[:0] = ['/opt/nvidia/nsight-compute/2025.2.1/extras/python', str(work / 'harness/ncu_helpers')]
import ncu_report
from ncu_utils import metric_value_at

all_results = {}
for directory in sorted((work / 'profile').iterdir()):
    if not (directory / 'per_pc.json').exists():
        continue
    report = ncu_report.load_report(str(directory / 'kernel.ncu-rep'))
    action = report.range_by_idx(0).action_by_idx(0)
    values = {}
    for key in ['thread_inst_executed_true', 'thread_inst_executed']:
        m = action[key]
        pcs = m.correlation_ids()
        values[key] = {pcs.as_uint64(i):metric_value_at(m,i) for i in range(m.num_instances())}
    rows = json.loads((directory / 'per_pc.json').read_text())
    results = []
    for r in sorted(rows, key=lambda r:r.get('long_scoreboard_not_issued',0), reverse=True)[:12]:
        pc=int(r['pc'],16)
        true=values['thread_inst_executed_true'].get(pc,0)
        threads=values['thread_inst_executed'].get(pc,0)
        results.append(dict(offset=r['offset'], sass=r['sass'], executed_warps=r.get('inst_executed'),
                            executed_threads=threads, predicate_true_threads=true,
                            predicate_true_fraction=true/threads if threads else None,
                            long_scoreboard_not_issued=r.get('long_scoreboard_not_issued')))
    all_results[directory.name] = results
    print(directory.name)
    for r in results[:5]:
        print(r['offset'], r['predicate_true_fraction'], r['sass'])
(work / 'analysis/groups_barrier_predicates.json').write_text(json.dumps({
    'interpretation': 'The predecessor is a potentially blocking mbarrier.try_wait. A successful predicate is observed at return and does not prove that the phase was complete on entry. These counters cannot split query-return latency from time suspended on the barrier.',
    'profiles': all_results,
}, indent=2))
