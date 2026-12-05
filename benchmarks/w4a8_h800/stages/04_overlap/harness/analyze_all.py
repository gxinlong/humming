import sys,json,collections
from pathlib import Path
sys.path[:0]=['/opt/nvidia/nsight-compute/2025.2.1/extras/python',str(Path(__file__).parent/'ncu_helpers')]
import ncu_report
from extract_stall_hotspots import collect_per_pc,aggregate_by_source_line,write_report
from plot_timeline import ascii_plot
from ncu_utils import per_instance_values
p=Path(sys.argv[1]);report=ncu_report.load_report(str(p/'reports/full.ncu-rep'))
summaries=[]
keys=['gpu__time_duration.sum','sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed','dram__bytes.sum.per_second','dram__bytes_read.sum','lts__throughput.avg.pct_of_peak_sustained_elapsed','smsp__issue_active.avg.per_cycle_active','smsp__warps_eligible.avg.per_cycle_active','sm__warps_active.avg.pct_of_peak_sustained_active','launch__registers_per_thread','launch__shared_mem_per_block','smsp__sass_inst_executed_op_local_ld.sum','smsp__sass_inst_executed_op_local_st.sum']
for i in range(report.range_by_idx(0).num_actions()):
 a=report.range_by_idx(0).action_by_idx(i);out=p/'analysis'/str(i);out.mkdir(parents=True,exist_ok=True)
 metrics={}
 for k in a.metric_names():
  try:metrics[k]={'value':a[k].value(),'unit':a[k].unit()}
  except:pass
 (out/'metrics.json').write_text(json.dumps(metrics,indent=2,default=str))
 im=a['inst_executed'];pcs=im.correlation_ids();sass={pcs.as_uint64(j):a.sass_by_pc(pcs.as_uint64(j)) for j in range(im.num_instances())}
 (out/'sass.txt').write_text('\n'.join(f'{pc:#x} {s}' for pc,s in sass.items()))
 (out/'rules.json').write_text(json.dumps(a.rule_results_as_dicts(),indent=2,default=str))
 summary={k:metrics.get(k) for k in keys};summary['kernel']=a.name();summaries.append(summary)
 write_report(aggregate_by_source_line(a,collect_per_pc(a)),out/'hotspots.txt',str(i))
 plots=[]
 for k in a.metric_names():
  if k.startswith('pmsampling:') and any(x in k for x in ['tensor','dram__throughput','warps_active']):
   try:plots.extend(ascii_plot(per_instance_values(a,k),k,max_rows=8))
   except:pass
 (out/'pm.txt').write_text('\n'.join(plots))
(p/'analysis/summary.json').write_text(json.dumps(summaries,indent=2));print(json.dumps(summaries,indent=2))
