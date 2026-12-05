import json,sys,collections
from pathlib import Path
sys.path.insert(0,'/opt/nvidia/nsight-compute/2025.2.1/extras/python')
import ncu_report
keys=['gpu__time_duration.sum','sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed','dram__throughput.avg.pct_of_peak_sustained_elapsed','dram__bytes.sum.per_second','dram__bytes_read.sum','lts__throughput.avg.pct_of_peak_sustained_elapsed','smsp__issue_active.avg.per_cycle_active','smsp__warps_eligible.avg.per_cycle_active','sm__warps_active.avg.pct_of_peak_sustained_active','launch__registers_per_thread','launch__shared_mem_per_block','smsp__sass_inst_executed_op_local_ld.sum','smsp__sass_inst_executed_op_local_st.sum']
for name in sys.argv[1:]:
 p=Path(name)
 r=ncu_report.load_report(str(p/'reports/full.ncu-rep'));a=r.range_by_idx(0).action_by_idx(0)
 metrics={}
 for k in a.metric_names():
  try:metrics[k]={'value':a[k].value(),'unit':a[k].unit()}
  except:pass
 (p/'analysis/metrics.json').write_text(json.dumps(metrics,indent=2,default=str))
 im=a['inst_executed']; pcs=im.correlation_ids(); sass={pcs.as_uint64(i):a.sass_by_pc(pcs.as_uint64(i)) for i in range(im.num_instances())};(p/'analysis/sass.json').write_text(json.dumps(sass,indent=2))
 with (p/'analysis/sass.txt').open('w') as f:
  for pc,s in sass.items(): f.write(f'{pc:#x} {s}\n')
 rules=a.rule_results_as_dicts();(p/'analysis/rules.json').write_text(json.dumps(rules,indent=2,default=str))
 summary={k:metrics.get(k) for k in keys};(p/'analysis/summary.json').write_text(json.dumps(summary,indent=2))
 print(name, json.dumps(summary),flush=True)
 print('warpgroups',collections.Counter(s for s in sass.values() if 'WARPGROUP.DEPBAR' in s),flush=True)
