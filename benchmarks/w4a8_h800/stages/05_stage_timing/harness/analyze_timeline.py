"""Analyze uint32 clock intervals. Never add overlapping or cross-pass windows."""
import json,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def stat(x):
 x=np.asarray(x)
 return dict(n=int(x.size),mean=float(x.mean()),p10=float(np.percentile(x,10)),p50=float(np.percentile(x,50)),p90=float(np.percentile(x,90)),p99=float(np.percentile(x,99))) if x.size else {}
out={}
for p in sorted((root/'profile').glob('pairs_clock_*')):
 fs=list((p/'harness').glob('*.npy'))
 if not fs or not (p/'analysis/metrics.json').exists():continue
 c=json.loads((p/'harness/metadata.json').read_text())['candidates'][0]
 a=np.load(fs[0]).astype(np.uint32)
 row={'profile':str(p.relative_to(root)),'name':c['name'],'roles':{}}
 row['ncu']=json.loads((p/'analysis/metrics.json').read_text())
 for role in range(3):
  x=a[:,:,role,:,:,:];v=(x[...,0]!=0)&(x[...,1]!=0)
  if not v.any():continue
  mid=np.zeros_like(v);mid[...,4:28]=True
  if x.shape[-1]==2:
   d=x[...,1]-x[...,0]
   row['roles'][role]={'all':stat(d[v]),'inner':stat(d[v&mid]),'period':stat(np.diff(x[...,0],axis=-1)[v[...,1:]&v[...,:-1]])}
  else:
   d=np.diff(x[...,:7 if c['name']=='joint_consumer' else 4],axis=-1)
   row['roles'][role]={'joint_inner':[stat(d[...,j][v&mid]) for j in range(d.shape[-1])],'period':stat(np.diff(x[...,0],axis=-1)[v[...,1:]&v[...,:-1]])}
 if c['name'].startswith('mma_gap'):
  samples=[]
  for replay in range(a.shape[0]):
   for cta in range(132):
    for tile in range(4):
     raw=a[replay,cta,:2,tile,1:31,:]
     if not np.all(raw):continue
     base=int(raw[0,0,0]); intervals=[]
     for role in range(2):
      intervals.append([(((int(s)-base+2**31)%2**32)-2**31,((int(e)-base+2**31)%2**32)-2**31) for s,e in raw[role]])
     lo=max(intervals[0][0][0],intervals[1][0][0]);hi=min(intervals[0][-1][1],intervals[1][-1][1]);overlap=0
     for s,e in intervals[0]:
      for ss,ee in intervals[1]:overlap+=max(0,min(e,ee,hi)-max(s,ss,lo))
     duration=hi-lo
     samples.append(dict(replay=replay,cta=cta,tile=tile,window_cycles=duration,intersection_cycles=overlap,fraction=overlap/duration))
  row['both_no_mma_intersection']={'samples':samples,'fraction':stat([s['fraction'] for s in samples]),'weighted_fraction':sum(s['intersection_cycles'] for s in samples)/sum(s['window_cycles'] for s in samples)}
 out[c['name']]=row
(root/'analysis/timeline.json').write_text(json.dumps(out,indent=2)+'\n')
for n in ['probe_empty','stage_total','convert_issue','tma_ready','raw_lds','mma_wait','scale','mma_lifetime','mma_tail','mma_gap','mma_gap_prefetch','prologue','epilogue','scheduler','tile_all','producer_free','tma_submit']:
 x=out.get(n)
 if not x:continue
 print(n,{r:{k:round(v.get('mean',0),2) for k,v in d.items()} for r,d in x['roles'].items()})
 if 'both_no_mma_intersection' in x:print('both gap fraction',x['both_no_mma_intersection']['weighted_fraction'])
