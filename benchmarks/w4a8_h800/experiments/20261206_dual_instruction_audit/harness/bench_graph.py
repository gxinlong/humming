"""Benchmark the W4A8 gate/up operator using one captured wrapper call per graph."""
import argparse
import collections
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
from itertools import accumulate
from pathlib import Path

import torch
import sgl_kernel
from sgl_kernel import cutlass_w4a8_moe_mm


def make_inputs(f, seed):
    torch.manual_seed(seed)
    device = "cuda"
    m, n, k = f["routed_rows"], f["gemm_N"], f["gemm_K"]
    ms = f["M_per_expert"]
    e = len(ms)
    assert (m, n, k, e) == (40960, 2048, 4096, 512) and sum(ms) == m
    starts = list(accumulate([0] + ms))[:-1]
    meta = f["wrapper_inputs"]
    d = torch.full((m,n), float("nan"), dtype=torch.bfloat16, device=device)
    a = torch.randn((m,k), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
    b = torch.randint(-128,128,(e,n,k//2), dtype=torch.int8, device=device)
    sa = torch.tensor([0.125], dtype=torch.float32, device=device)
    sb = torch.empty((e,k//512,n*4),dtype=torch.bfloat16,device=device).uniform_(0.005,0.025)
    offsets = torch.tensor(starts, dtype=torch.int32, device=device)
    problems = torch.tensor([(n,x,k) for x in ms], dtype=torch.int32, device=device)
    a_st = torch.full((e,3),k, dtype=torch.int64, device=device)
    d_st = torch.full((e,3),n, dtype=torch.int64, device=device)
    args = (d,a,b,sa,sb,offsets,problems,a_st,a_st,d_st,d_st,meta["chunk_size"],meta["topk"])
    for key, val in zip(("d","a","b","a_scales","b_scales","experts_offsets","problem_sizes",
                         "a_strides","b_strides","d_strides","s_strides"), args[:11], strict=True):
        assert list(val.shape)==meta[key]["shape"] and str(val.dtype)==meta[key]["dtype"]
        assert list(val.stride())==f["tensor_strides"][key]
    return args, starts


def check_output(args, ms, offsets):
    d,a,b,sa,sb = args[:5]
    cols = [0,127,1024,2047]
    worst = 0.
    for e in [0,ms.index(min(ms)),ms.index(max(ms)),len(ms)-1]:
        row = offsets[e]+ms[e]-1
        byte = b[e,cols,:].int()
        # Low and high halves are signed four-bit values.
        weights = torch.stack((((byte&15)^8)-8, ((byte>>4&15)^8)-8),dim=-1).flatten(1)
        scales = sb[e].view(8,-1,4)[:,cols,:].permute(1,0,2).reshape(len(cols),32)
        expected = (weights.float().view(len(cols),32,128) * a[row].float().view(1,32,128)
                    ).sum(-1).mul(scales.float()).sum(-1).mul(sa)
        result = d[row,cols].float()
        torch.testing.assert_close(result, expected, rtol=.015, atol=.012)
        worst = max(worst, (result-expected).abs().max().item())
    return dict(sampled_output_elements=16, max_abs_error=worst,rtol=.015,atol=.012)


def kernel_version():
    try:
        return importlib.metadata.version("sgl-kernel")
    except importlib.metadata.PackageNotFoundError:
        return getattr(sgl_kernel, "__version__", None)


def native_paths():
    maps = Path("/proc/self/maps").read_text().splitlines()
    paths = sorted({s.split()[-1] for s in maps if "/sgl_kernel/" in s and ".so" in s})
    def sha(p):
        with open(p,"rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()
    return {p:sha(p) for p in paths if Path(p).is_file()}


def distribution(xs):
    return dict(count=len(xs), mean_us=statistics.mean(xs), median_us=statistics.median(xs),
                min_us=min(xs),max_us=max(xs))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    here=Path(__file__).resolve().parent
    p.add_argument("--fixture",type=Path,default=here/"gate_up_pp0_layer6.json")
    p.add_argument("--output",type=Path,default=here/"bench_result.json")
    p.add_argument("--profile-trace",type=Path,default=here/"standalone_graph.trace.json")
    p.add_argument("--warmup",type=int,default=10)
    p.add_argument("--iters",type=int,default=100)
    p.add_argument("--profile-iters",type=int,default=10,help="Separate untimed run, use 0 to disable")
    p.add_argument("--seed",type=int,default=20261203)
    opt=p.parse_args()
    assert opt.iters>0 and opt.warmup>=0 and opt.profile_iters>=0
    f=json.loads(opt.fixture.read_text())
    args, starts=make_inputs(f,opt.seed)
    # One eager bootstrap happens outside capture and outside the measured block.
    cutlass_w4a8_moe_mm(*args)
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cutlass_w4a8_moe_mm(*args)
    begin=torch.cuda.Event(enable_timing=True)
    end=torch.cuda.Event(enable_timing=True)
    # Materialize the two timing events before replay.
    begin.record()
    end.record()
    end.synchronize()
    for _ in range(opt.warmup):
        graph.replay()
    begin.record()
    for _ in range(opt.iters):
        graph.replay()
    end.record()
    end.synchronize()
    ms=begin.elapsed_time(end)
    # Output must have been written by the captured graph, not just by bootstrap.
    args[0].fill_(float("nan"))
    graph.replay()
    check=check_output(args,f['M_per_expert'], starts)
    props=torch.cuda.get_device_properties(0)
    r=dict(host=platform.node(),gpu=str(props),torch=str(torch.__version__),cuda=torch.version.cuda,
           device_uuid=str(getattr(props,"uuid",None)),sgl_kernel_path=sgl_kernel.__file__,
           sgl_kernel_version=kernel_version(),
           loaded_sgl_kernel_binaries=native_paths(),
           visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
           git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=here,text=True).strip(),
           seed=opt.seed,input_data="synthetic finite random FP8, packed INT4 and BF16 scales; captured routing",
           fixture_sha256=hashlib.sha256(opt.fixture.read_bytes()).hexdigest(),check=check,
           graph_calls_per_replay=1, graph_warmups=opt.warmup, measured_replays=opt.iters,
           unprofiled_block_ms=ms, unprofiled_mean_us=1000*ms/opt.iters)
    opt.output.write_text(json.dumps(r,indent=2)+'\n')
    print("CUDA graph block",ms,"ms; average",r['unprofiled_mean_us'],"us",flush=True)
    if opt.profile_iters:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
            for _ in range(opt.profile_iters):
                graph.replay()
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(opt.profile_trace))
        trace=json.loads(opt.profile_trace.read_text())
        groups=collections.defaultdict(list)
        for ev in trace["traceEvents"]:
            if ev.get("cat") in ("kernel","gpu_memset","gpu_memcpy"):
                groups[(ev["cat"],ev["name"])].append(ev["dur"])
        r["profiled_device_activities"]=[
            dict(cat=cat,name=name,**distribution(xs)) for (cat,name),xs in groups.items()]
        r["profiled_replays"]=opt.profile_iters
        opt.output.write_text(json.dumps(r,indent=2)+'\n')
        mains=[g for g in r['profiled_device_activities'] if "GemmUniversal" in g['name']]
        assert len(mains)==1 and mains[0]['count']==opt.profile_iters, "GEMM nodes were not traced"
        print("Profiled main GEMM",mains[0]["mean_us"],"us",flush=True)


if __name__=="__main__":
    with torch.inference_mode():
        main()
