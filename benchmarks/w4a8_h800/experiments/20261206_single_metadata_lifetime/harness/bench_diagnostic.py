"""Humming-only reproduction and candidate evaluation of the historical workload."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import time

import torch
import humming
from humming import dtypes, ops
from humming.config import ComputeConfig, GemmType
from humming.schema import HummingInputSchema, HummingWeightSchema
from humming.transform import prepare_and_transform_humming_tensors
if os.environ.get('HUMMING_WEIGHT_LAYOUT') == 'ordinary':
    import dataclasses
    from humming.transform import prepare_layer_config, transform_humming_tensors
    def prepare_and_transform_humming_tensors(tensors, **kwargs):
        layer = prepare_layer_config(tensors=tensors, **kwargs)
        layer = dataclasses.replace(layer, use_packed_k_layout=False)
        return layer, transform_humming_tensors(layer, tensors)
from humming.tune import get_heuristics_config
from bench_graph import make_inputs, check_output

if os.environ.get('HUMMING_NVRTC_PATH'):
    import humming.jit.compiler as humming_compiler
    humming_compiler.get_nvrtc_library_path = lambda: os.environ['HUMMING_NVRTC_PATH']

if os.environ.get('HUMMING_LINEINFO') == '1':
    from humming.jit.compiler import NVRTCCompiler
    original_flags = NVRTCCompiler.get_flags
    NVRTCCompiler.get_flags = classmethod(
        lambda cls, *args, **kwargs: original_flags(*args, **kwargs) + ['-lineinfo'])

HERE = Path(__file__).resolve().parent


def exclusive():
    uuid = 'GPU-' + str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
    txt = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                   '--format=csv,noheader,nounits'], text=True)
    pids = sorted(int(p) for u,p in csv.reader(txt.splitlines()) if u.strip() == uuid)
    assert pids == [os.getpid()], (pids, os.getpid(), uuid)
    return pids


def telemetry():
    return subprocess.check_output(['nvidia-smi', '-i', os.environ.get('CUDA_VISIBLE_DEVICES','0'),
        '--query-gpu=uuid,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit',
        '--format=csv,noheader'], text=True).strip()


def capture(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def measure(g):
    exclusive()
    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    begin.record(); end.record(); end.synchronize()
    for _ in range(10):
        g.replay()
    begin.record()
    for _ in range(100):
        g.replay()
    end.record(); end.synchronize()
    exclusive()
    return begin.elapsed_time(end) * 10


def compare(x, y):
    sq = norm = mx = identical = violations = 0
    finite = True
    for xx, yy in zip(x.split(1024), y.split(1024), strict=True):
        xx, yy = xx.float(), yy.float()
        err = xx - yy
        vals = torch.stack((err.square().sum(), yy.square().sum(), err.abs().max(),
            (xx == yy).sum(), (torch.isfinite(xx)&torch.isfinite(yy)).all(),
            (err.abs() > (0.001 + .001*yy.abs())).sum())).tolist()
        sq += vals[0]; norm += vals[1]; mx = max(mx, vals[2]); identical += int(vals[3])
        finite &= bool(vals[4]); violations += int(vals[5])
    return dict(finite=finite, relative_rmse=(sq/max(norm,1e-30))**.5,
                max_abs=mx, fraction_identical=identical/x.numel(),
                violations_atol_rtol_0_001=violations, elements=x.numel())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',default='baseline')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--configs',type=Path)
    p.add_argument('--reference',type=Path)
    p.add_argument('--save-reference',type=Path)
    p.add_argument('--seed',type=int,default=20261203)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--profile',type=Path)
    p.add_argument('--ncu',action='store_true')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--require-bitwise',action='store_true')
    p.add_argument('--fixture',type=Path)
    opt=p.parse_args()
    fixture=opt.fixture or HERE/'gate_up_pp0_layer6.json'
    f=json.loads(fixture.read_text())
    args,starts=make_inputs(f,opt.seed)
    d,a,b,sa,sb=args[:5]
    e,n,k=512,2048,4096
    bh=b.bitwise_xor(-120).view(torch.int32)
    sh=sb.view(e,8,n,4).permute(0,2,1,3).reshape(e,n,k//128).contiguous()
    layer,tensors=prepare_and_transform_humming_tensors(
        dict(weight=bh,weight_scale=sh),shape_n=n,shape_k=k,num_experts=e,
        weight_schema=HummingWeightSchema(b_dtype=dtypes.uint4,bs_dtype=dtypes.bfloat16,
                                          weight_scale_group_size=128),
        input_schema=HummingInputSchema(a_dtype=dtypes.float8e4m3,input_quant_mode='static_tensor'),
        torch_dtype=torch.bfloat16,device=torch.cuda.current_device())
    del bh,sh
    layout=torch.tensor(starts+[a.shape[0]],dtype=torch.int64,device='cuda')
    cc=ComputeConfig(gemm_type=GemmType.GROUPED_CONTIGUOUS)
    historical=json.loads((HERE/'paired.json').read_text())['tune']
    configs=json.loads(opt.configs.read_text()) if opt.configs else [dict(name='historical',tune=historical)]
    reference=torch.load(opt.reference,map_location='cuda',weights_only=True) if opt.reference else None
    kw=dict(inputs=a,outputs=d,input_scale=sa,expert_layout=layout,valid_shape_m=a.shape[0],
        locks=torch.zeros((2048,),dtype=torch.int32,device='cuda'),layer_config=layer.to_str(),
        compute_config=cc.to_str(),**tensors)
    rec=dict(host=socket.gethostname(),device=str(torch.cuda.get_device_properties(0)),
        torch=str(torch.__version__),cuda=torch.version.cuda,humming_file=humming.__file__,
        seed=opt.seed,fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
        layer=json.loads(layer.to_str()),compute=json.loads(cc.to_str()),
        heuristic=get_heuristics_config(layer,shape_m=a.shape[0],gemm_type=GemmType.GROUPED_CONTIGUOUS),
        warmup=10,iterations=100,graph_calls=1,candidates=[])
    print(json.dumps({k:v for k,v in rec.items() if k!='candidates'}),flush=True)
    from humming.jit.compiler import Compiler, NVRTCCompiler
    from humming.jit.runtime import KernelRuntime
    from humming.kernel.humming import HummingKernel
    import humming.jit.compiler as compiler_module
    native_nvrtc = compiler_module.get_nvrtc_library_path
    native_flags = NVRTCCompiler.get_flags
    from humming.config.mma import WgmmaOpClassImpl
    native_generate = WgmmaOpClassImpl.generate_ptx
    native_register = HummingKernel.register_kernel
    native_init_kernel = HummingKernel.init_kernel
    graphs=[]
    lock_buffers=[]
    import numpy as np
    for cfg in configs:
        kw['locks'] = torch.zeros((132*3*4*32*cfg.get("trace_width",2),), dtype=torch.int32, device='cuda')
        lock_buffers.append(kw["locks"])
        include_root=cfg.get('include_root')
        if include_root:
            Compiler.humming_include_dir=staticmethod(lambda: include_root)
        compiler_module.get_nvrtc_library_path=(lambda: cfg['nvrtc']) if cfg.get('nvrtc') else native_nvrtc
        NVRTCCompiler._get_version.cache_clear()
        NVRTCCompiler.get_flags=classmethod(lambda cls,*args,**kwargs: [
            ('--ptxas-options=--register-usage-level='+str(cfg.get('register_usage_level',10)))
            if flag.startswith('--ptxas-options=--register-usage-level=') else flag
            for flag in native_flags(*args,**kwargs)] + cfg.get("extra_flags", []))
        def generated_ptx(self, *args, **kwargs):
            code = native_generate(self, *args, **kwargs)
            if cfg.get('write_only_first') and kwargs.get('has_scale_d', True):
                return 'if (pred) {\n' + code + '\n} else {\n' + code.replace('"+f"', '"=f"').replace('"+r"', '"=r"') + '\n}'
            return code
        WgmmaOpClassImpl.generate_ptx = generated_ptx
        def init_candidate(self):
            if cfg.get('producer_threads'):
                self.num_load_threads = cfg['producer_threads']
                self.num_threads = self.num_math_threads + self.num_load_threads
                budget = 65536 // self.num_threads // 8 * 8
                producer_budget = self.producer_registers * self.num_load_threads
                if cfg.get('converter_registers'):
                    producer_budget = self.producer_registers * 128 + cfg['converter_registers'] * (self.num_load_threads - 128)
                self.consumer_registers = min(248, (budget * self.num_threads - producer_budget) // self.num_math_threads // 8 * 8)
            native_init_kernel(self)
        HummingKernel.init_kernel = init_candidate
        def register_candidate(self):
            if cfg.get('override_cubin'):
                self.kernel_filename = cfg['override_cubin']
            if cfg.get('diagnostic_patch'):
                from patch_diagnostic import patch_cubin
                self.kernel_filename = patch_cubin(self.kernel_filename, cfg['diagnostic_patch'])
            native_register(self)
        HummingKernel.register_kernel = register_candidate
        KernelRuntime._instances.clear()
        HummingKernel._str2kernel_cache.clear()
        entry=dict(name=cfg['name'],tune=cfg['tune'],concurrent=False,
                   include_root=include_root,nvrtc=compiler_module.get_nvrtc_library_path(),
                   compiler=NVRTCCompiler.signature())
        print('BEGIN',entry,flush=True)
        try:
            tuning_list = cfg['tune'] if isinstance(cfg['tune'], list) else [cfg['tune']]
            tuning_strings = [json.dumps(tune) for tune in tuning_list]
            streams = [torch.cuda.Stream() for _ in tuning_strings] if cfg.get('concurrent') else None
            def fn():
                if cfg.get('public_api'):
                    ops.humming_gemm_bucketed(**kw, tuning_configs=tuning_list, streams=streams)
                    return
                if streams:
                    current = torch.cuda.current_stream()
                    for stream in streams:
                        stream.wait_stream(current)
                    for tuning_string, stream in zip(tuning_strings, streams, strict=True):
                        with torch.cuda.stream(stream):
                            ops.humming_gemm(**kw,tuning_config=tuning_string)
                    for stream in streams:
                        current.wait_stream(stream)
                else:
                    for tuning_string in tuning_strings:
                        ops.humming_gemm(**kw,tuning_config=tuning_string)
            start=time.monotonic()
            g=capture(fn)
            entry['compile_capture_s']=time.monotonic()-start
            entry['gemm_kernels_per_call']=len(tuning_strings)
            compiled=list(HummingKernel._id2kernel.values())[-1]
            entry['cubin']=compiled.kernel_filename
            entry['cubin_sha256']=hashlib.sha256(Path(compiled.kernel_filename).read_bytes()).hexdigest()
            entry['actual_threads'] = dict(total=compiled.num_threads, math=compiled.num_math_threads,
                producer=compiled.num_load_threads, producer_registers=compiled.producer_registers,
                consumer_registers=compiled.consumer_registers)
            d.fill_(float('nan')); g.replay(); torch.cuda.synchronize()
            if opt.ncu:
                opt.output.write_text(json.dumps({**rec, 'candidates': [entry]}, indent=2))
                exclusive()
                if os.environ.get('HUMMING_NCU_RANGE'):
                    torch.cuda.cudart().cudaProfilerStart()
                ncu_samples=[]
                if cfg.get('ncu_stage_sweep'):
                    for target in range(4,28):
                        kw['locks'][0]=target
                        torch.cuda.synchronize()
                        g.replay()
                        torch.cuda.synchronize()
                        ncu_samples.append(kw['locks'].cpu().numpy().copy())
                else:
                    for _ in range(1 if cfg.get("trace_kind") else 16): g.replay()
                    torch.cuda.synchronize()
                if os.environ.get('HUMMING_NCU_RANGE'):
                    torch.cuda.cudart().cudaProfilerStop()
                exclusive()
                if cfg.get('trace_kind'):
                    trace_path=opt.output.parent/(opt.output.stem+'_'+cfg['name']+'_trace.npy')
                    if cfg.get('ncu_stage_sweep'):
                        np.save(trace_path,np.stack(ncu_samples).reshape(24,1,132,3,4,32,cfg.get("trace_width",2)))
                    else:
                        np.save(trace_path,kw['locks'].cpu().numpy().reshape(1,132,3,4,32,cfg.get("trace_width",2)))
                return
            if min(f['M_per_expert']) > 0:
                entry['fp32_sample']=check_output(args,f['M_per_expert'],starts)
            else:
                # Empty experts have no output row; independently sample only valid experts.
                nonempty=[i for i,x in enumerate(f['M_per_expert']) if x]
                worst=0.
                for expert in [nonempty[0],min(nonempty,key=lambda i:f['M_per_expert'][i]),
                               max(nonempty,key=lambda i:f['M_per_expert'][i]),nonempty[-1]]:
                    row=starts[expert]+f['M_per_expert'][expert]-1;cols=[0,127,1024,2047]
                    byte=b[expert,cols,:].int()
                    weights=torch.stack((((byte&15)^8)-8,((byte>>4&15)^8)-8),dim=-1).flatten(1)
                    scales=sb[expert].view(8,-1,4)[:,cols,:].permute(1,0,2).reshape(4,32)
                    expected=(weights.float().view(4,32,128)*a[row].float().view(1,32,128)).sum(-1).mul(scales.float()).sum(-1).mul(sa)
                    torch.testing.assert_close(d[row,cols].float(),expected,rtol=.015,atol=.012)
                    worst=max(worst,(d[row,cols].float()-expected).abs().max().item())
                entry['fp32_sample']=dict(sampled_output_elements=16,max_abs_error=worst,rtol=.015,atol=.012)
            if reference is None:
                reference=d.clone()
            entry['check']=compare(d,reference)
            assert entry['check']['finite'] and entry['check']['relative_rmse'] < 0.001, entry['check']
            if opt.require_bitwise:
                assert entry['check']['fraction_identical'] == 1.0, entry['check']
            if opt.save_reference:
                torch.save(reference.cpu(),opt.save_reference)
            entry['telemetry_before']=telemetry()
            entry['times_us']=[measure(g) for _ in range(opt.rounds)] if not opt.smoke else []
            entry['mean_us']=statistics.mean(entry['times_us']) if entry['times_us'] else None
            entry['telemetry_after']=telemetry()
            if cfg.get('trace_kind'):
                samples=[]
                targets=list(range(4,28)) if cfg.get('trace_sweep') else [16]
                for target in targets:
                    kw['locks'][0]=target
                    torch.cuda.synchronize()
                    exclusive()
                    for _ in range(8):
                        g.replay(); torch.cuda.synchronize()
                        samples.append(kw['locks'].cpu().numpy().copy())
                    exclusive()
                trace_path=opt.output.parent/(opt.output.stem+'_'+cfg['name']+'_trace.npy')
                np.save(trace_path,np.stack(samples).reshape(len(targets),8,132,3,4,32,cfg.get("trace_width",2)))
                entry['trace_file']=str(trace_path)
                entry['trace_targets']=targets
            graphs.append((entry,g))
        except Exception as exc:
            entry['error']=str(exc)
            import traceback
            traceback.print_exc()
            print('ERROR',repr(exc),flush=True)
        rec['candidates'].append(entry)
        opt.output.write_text(json.dumps(rec,indent=2)+'\n')
        print('RESULT',json.dumps(entry),flush=True)
    if opt.mode=='paired' and not opt.smoke:
        for round_id in range(opt.rounds):
            for entry,g in (graphs if round_id%2==0 else graphs[::-1]):
                entry.setdefault('paired_times_us',[]).append(measure(g))
        opt.output.write_text(json.dumps(rec,indent=2)+'\n')
    if any('error' in entry for entry in rec['candidates']):
        raise RuntimeError('One or more candidates failed; see results JSON')
    if opt.profile:
        from torch.profiler import profile,ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
            for _ in range(10): graphs[-1][1].replay()
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(opt.profile))


if __name__=='__main__':
    with torch.inference_mode(): main()
