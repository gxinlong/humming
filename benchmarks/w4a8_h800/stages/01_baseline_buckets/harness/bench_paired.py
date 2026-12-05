"""Paired grouped-contiguous comparison, using the original CUTLASS benchmark inputs."""
import collections
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
# Keep the requested Python and torch. Expose only the missing baseline package via fallback.
sys.path.append("/opt/sglang-cu130/lib/python3.12/site-packages")
import torch
from bench_graph import make_inputs, check_output, native_paths
from sgl_kernel import cutlass_w4a8_moe_mm
from humming import dtypes, ops
from humming.config import ComputeConfig, GemmType
from humming.schema import HummingInputSchema, HummingWeightSchema
from humming.transform import prepare_and_transform_humming_tensors
from humming.tune import get_heuristics_config


def wait_idle():
    uuid = 'GPU-' + str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
    for _ in range(120):
        txt = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                      "--format=csv,noheader,nounits"],text=True)
        pids = sorted(int(p) for u,p in csv.reader(txt.splitlines()) if u.strip()==uuid)
        if pids == [os.getpid()]:
            return pids
        time.sleep(1)
    raise RuntimeError(f'GPU not exclusive: {pids=} {os.getpid()=}')


def capture(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def time_graph(g):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    end.record()
    end.synchronize()
    for _ in range(10):
        g.replay()
    begin.record()
    for _ in range(100):
        g.replay()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end)


def profile(g, key):
    from torch.profiler import profile as torch_profile, ProfilerActivity
    with torch_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize()
    dest = HERE/f'{key}.trace.json'
    p.export_chrome_trace(str(dest))
    groups, by_name = collections.defaultdict(list), collections.defaultdict(list)
    for ev in json.loads(dest.read_text())['traceEvents']:
        if ev.get('cat') in ('kernel','gpu_memset','gpu_memcpy'):
            groups[ev['args']['correlation']].append(ev)
            by_name[ev['name']].append(ev['dur'])
    assert len(groups)==10
    spans = [max(e['ts']+e['dur'] for e in es)-min(e['ts'] for e in es) for es in groups.values()]
    return dict(activities={k:v for k,v in by_name.items()},span_us=spans)


def main():
    fpath = BASE/'gate_up_pp0_layer6.json'
    f = json.loads(fpath.read_text())
    args, starts = make_inputs(f,20261203)
    d,a,b,sa,sb = args[:5]
    e,n,k = 512,2048,4096
    # Convert signed two's-complement nibbles to offset-binary without requantization.
    b_hum = b.bitwise_xor(-120).view(torch.int32)
    sb_hum = sb.view(e,8,n,4).permute(0,2,1,3).reshape(e,n,k//128).contiguous()
    layer,tensors = prepare_and_transform_humming_tensors(
        dict(weight=b_hum,weight_scale=sb_hum),shape_n=n,shape_k=k,num_experts=e,
        weight_schema=HummingWeightSchema(b_dtype=dtypes.uint4,bs_dtype=dtypes.bfloat16,
                                          weight_scale_group_size=128),
        input_schema=HummingInputSchema(a_dtype=dtypes.float8e4m3,input_quant_mode='static_tensor'),
        torch_dtype=torch.bfloat16,device=torch.cuda.current_device())
    del b_hum,sb_hum
    layout = torch.tensor(starts+[a.shape[0]],dtype=torch.int64,device='cuda')
    cc = ComputeConfig(gemm_type=GemmType.GROUPED_CONTIGUOUS)
    tune = get_heuristics_config(layer,shape_m=a.shape[0],gemm_type=GemmType.GROUPED_CONTIGUOUS)
    hd = torch.full_like(d,float('nan'))
    kw = dict(inputs=a,outputs=hd,input_scale=sa,expert_layout=layout,valid_shape_m=a.shape[0],
              locks=torch.zeros((2048,),dtype=torch.int32,device='cuda'),layer_config=layer.to_str(),
              compute_config=cc.to_str(),tuning_config=json.dumps(tune),**tensors)
    print('layer',layer.to_str(),'tuning',tune,flush=True)
    cut=lambda:cutlass_w4a8_moe_mm(*args)
    hum=lambda:ops.humming_gemm(**kw)
    graphs={'cutlass':capture(cut),'humming':capture(hum)}
    for g in graphs.values():
        g.replay()
    torch.cuda.synchronize()
    # Compare every routed output, and check against dequantized FP32 sample independently.
    sq=0.; norm=0.; mx=0.; identical=0; finite=True
    for x,y in zip(hd.split(1024),d.split(1024),strict=True):
        x,y=x.float(),y.float()
        err=x-y
        stats=torch.stack((err.square().sum(), y.square().sum(),err.abs().max(),(x==y).sum(),
                          (torch.isfinite(x)&torch.isfinite(y)).all())).tolist()
        sq+=stats[0]; norm+=stats[1]; mx=max(mx,stats[2]); identical+=int(stats[3]); finite &= bool(stats[4])
    chk=dict(finite=finite,relative_rmse=(sq/norm)**.5,max_abs=mx,fraction_identical=identical/d.numel())
    print('cross-check',chk,flush=True)
    assert finite and chk['relative_rmse'] < .02, chk
    chk['cutlass_vs_fp32']=check_output(args,f['M_per_expert'],starts)
    chk['humming_vs_fp32']=check_output((hd,*args[1:]),f['M_per_expert'],starts)
    rec=dict(host=socket.gethostname(),device=str(torch.cuda.get_device_properties(0)),torch=str(torch.__version__),
             cuda=torch.version.cuda,humming_version=importlib.metadata.version('humming-kernels'),
             python=sys.executable,cutlass_libs=native_paths(),fixture_sha256=hashlib.sha256(fpath.read_bytes()).hexdigest(),
             layer=json.loads(layer.to_str()),compute=json.loads(cc.to_str()),tune=tune,check=chk,
             warmup=10,iterations=100,exclusive_gpu_pids=[],blocks=[],prof={})
    for order in [('cutlass','humming'),('humming','cutlass'),('cutlass','humming')]:
        for key in order:
            rec['exclusive_gpu_pids'].append(wait_idle())
            ms = time_graph(graphs[key])
            rec['blocks'].append(dict(backend=key,block_ms=ms,mean_us=ms*10))
            print(key,'block ms',ms,flush=True)
    for key,g in graphs.items():
        wait_idle()
        rec['prof'][key]=profile(g,key)
    (HERE/'paired.json').write_text(json.dumps(rec,indent=2)+'\n')

if __name__=='__main__':
    with torch.inference_mode():
        main()
