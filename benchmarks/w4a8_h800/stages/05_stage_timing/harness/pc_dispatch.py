import sys,json,re,collections
from pathlib import Path
sys.path[:0]=['/opt/nvidia/nsight-compute/2025.2.1/extras/python',str(Path(__file__).parent/'ncu_helpers')]
import ncu_report
from ncu_utils import metric_value_at
from extract_stall_hotspots import collect_per_pc
for spec in sys.argv[1:]:
 name,path=spec.split('=',1);r=ncu_report.load_report(path);a=r.range_by_idx(0).action_by_idx(0)
 pcdata=collections.defaultdict(dict)
 for metric in ['inst_executed'] + [key for key in a.metric_names() if key.startswith('smsp__pcsamp_warps_issue_stalled_')]:
  try:m=a[metric];pcs=m.correlation_ids()
  except:continue
  for i in range(m.num_instances()):pcdata[pcs.as_uint64(i)][metric.removeprefix('smsp__pcsamp_warps_issue_stalled_')]=metric_value_at(m,i)
 base=min(pcdata);rows=[]
 for pc,vals in sorted(pcdata.items()):
  try:si=a.source_info(pc);src=f'{si.file_name()}:{si.line()}'
  except:src='unknown'
  s=a.sass_by_pc(pc).strip();rows.append(dict(pc=hex(pc),offset=hex(pc-base),sass=s,source=src,**vals))
 out=Path('analysis')/name;out.mkdir(parents=True,exist_ok=True);(out/'per_pc.json').write_text(json.dumps(rows,indent=2))
 for kind in ['dispatch_stall','dispatch_stall_not_issued']:
  top=sorted(rows,key=lambda x:x.get(kind,0),reverse=True)[:30];total=sum(x.get(kind,0) for x in rows)
  text=[f'{name} {kind}: total {total}']
  for x in top:text.append(f'{x["offset"]:>8} {x.get(kind,0):>5} exec={x.get("inst_executed",0):>8}  {x["sass"]}  {x["source"]}')
  (out/(kind+'.txt')).write_text('\n'.join(text))
  print('\n'.join(text[:17]))
 # Display a wide instruction context around the highest-dispatch PC.
 hot=max(range(len(rows)),key=lambda i:rows[i].get('dispatch_stall',0))
 (out/'hot_context.txt').write_text('\n'.join(f'{x["offset"]:>8} d={x.get("dispatch_stall",0):>4} ni={x.get("dispatch_stall_not_issued",0):>4} {x["sass"]}' for x in rows[max(0,hot-32):hot+40]))
