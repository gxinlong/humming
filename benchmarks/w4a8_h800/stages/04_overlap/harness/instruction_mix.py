import sys,json,collections,re
from pathlib import Path
sys.path[:0]=['/opt/nvidia/nsight-compute/2025.2.1/extras/python',str(Path(__file__).parent/'ncu_helpers')]
import ncu_report
from ncu_utils import metric_value_at
from extract_stall_hotspots import collect_per_pc
for path in sys.argv[1:]:
 p=Path(path);r=ncu_report.load_report(str(p/'reports/full.ncu-rep'));a=r.range_by_idx(0).action_by_idx(0)
 m=a['inst_executed'];pc=m.correlation_ids();counts=collections.Counter();static=collections.Counter()
 for i in range(m.num_instances()):
  s=a.sass_by_pc(pc.as_uint64(i)).strip();s=re.sub(r'^@!?\w+\s+','',s);op=s.split()[0].split('.')[0]
  counts[op]+=metric_value_at(m,i);static[op]+=1
 stalls=collections.Counter()
 for bytype in collect_per_pc(a).values():stalls.update(bytype)
 total=sum(stalls.values());data={'dynamic_instructions':dict(counts),'static_instructions':dict(static),'pc_sample_total':total,'pc_sample_percentages':{k:100*v/total for k,v in stalls.items()}}
 (p/'analysis/instruction_mix.json').write_text(json.dumps(data,indent=2));print(path,json.dumps(data))
