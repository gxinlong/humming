import json
import sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
records = []
for filename in sys.argv[1:]:
    rec = json.loads(Path(filename).read_text())
    for c in rec['candidates']:
        row = {k: c.get(k) for k in ['name', 'error', 'mean_us', 'paired_times_us', 'cubin', 'cubin_sha256']}
        if c.get('trace_file') and Path(c['trace_file']).exists():
            a = np.load(c['trace_file']).astype(np.uint32)
            role = [2] if c['name'] in ['producer_free','tma_submit'] else [0,1]
            a = a[:,:,role,:,:,:]
            valid = (a[...,0] != 0) & (a[...,1] != 0)
            d = a[...,1] - a[...,0]
            middle = np.zeros_like(valid); middle[...,4:28] = True
            def stats(vals):
                return dict(n=int(vals.size), mean=float(vals.mean()), p10=float(np.percentile(vals,10)), p50=float(np.median(vals)), p90=float(np.percentile(vals,90)), p99=float(np.percentile(vals,99))) if vals.size else {}
            row['duration_all_cycles'] = stats(d[valid])
            row['duration_inner_cycles'] = stats(d[valid & middle])
            starts = a[...,0]
            period = starts[...,1:] - starts[...,:-1]
            pvalid = valid[...,1:] & valid[...,:-1]
            row['start_period_cycles'] = stats(period[pvalid])
            row['unroll_duration_cycles'] = [stats(d[...,i::4][(valid & middle)[...,i::4]]) for i in range(4)]
            row['trace_file'] = c['trace_file']
        records.append(row)
        print(c['name'], 'paired_us',np.mean(c.get('paired_times_us',[])), 'window',row.get('duration_inner_cycles'),'period',row.get('start_period_cycles'),'error',c.get('error'))
(root/'analysis/probe_summary.json').write_text(json.dumps(records,indent=2)+'\n')
