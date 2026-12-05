import sys,json
from pathlib import Path
sys.path[:0]=['/opt/nvidia/nsight-compute/2025.2.1/extras/python',str(Path(__file__).parent/'ncu_helpers')]
import ncu_report
from ncu_utils import metric_value_at
r=ncu_report.load_report(sys.argv[1]);a=r.range_by_idx(0).action_by_idx(0);rows={}
for key in ['memory_l1_wavefronts_shared','memory_l1_wavefronts_shared_ideal','derived__memory_l1_wavefronts_shared_excessive','derived__memory_l1_conflicts_shared_nway']:
 m=a[key];pc=m.correlation_ids()
 for i in range(m.num_instances()):
  addr=pc.as_uint64(i);rows.setdefault(addr,{})[key]=metric_value_at(m,i)
base=min(a['inst_executed'].correlation_ids().as_uint64(i) for i in range(a['inst_executed'].num_instances()))
res=[]
for pc,v in rows.items():
 v['offset']=hex(pc-base);v['sass']=a.sass_by_pc(pc).strip();res.append(v)
res.sort(key=lambda x:x.get('derived__memory_l1_wavefronts_shared_excessive',0),reverse=True)
Path(sys.argv[2]).write_text(json.dumps(res,indent=2))
print(json.dumps(res[:12],indent=2))
