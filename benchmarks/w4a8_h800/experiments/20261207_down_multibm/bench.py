"""Reproduce the Down complete-call comparison on the confirmed expert routes."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import torch
from humming import dtypes, ops
from humming.config import ComputeConfig, GemmType
from humming.jit.compiler import NVRTCCompiler
import humming.jit.compiler as compiler_module
from humming.kernel.humming import HummingKernel
from humming.kernel.multitile import MultiTileGroupedKernel
from humming.schema import HummingInputSchema, HummingWeightSchema
from humming.transform import prepare_and_transform_humming_tensors
from humming.tune import get_heuristics_config

E, N, K = 512, 4096, 1024


def exclusive():
    uuid = 'GPU-' + str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
    data = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'
    ], text=True)
    pids = sorted(int(pid) for gpu, pid in csv.reader(data.splitlines()) if gpu.strip() == uuid)
    if pids != [os.getpid()]:
        raise RuntimeError(f'GPU is not exclusive: {pids}; own PID {os.getpid()}')


def telemetry():
    return subprocess.check_output([
        'nvidia-smi', '-i', os.environ.get('CUDA_VISIBLE_DEVICES', '0'),
        '--query-gpu=uuid,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit',
        '--format=csv,noheader'
    ], text=True).strip()


def measure(graph):
    exclusive()
    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    begin.record()
    end.record()
    end.synchronize()
    for _ in range(10):
        graph.replay()
    begin.record()
    for _ in range(100):
        graph.replay()
    end.record()
    end.synchronize()
    exclusive()
    return begin.elapsed_time(end) * 10  # milliseconds / 100 * 1000 = microseconds


def offsets(counts):
    result = [0]
    for count in counts:
        result.append(result[-1] + count)
    return result


def compare(actual, reference):
    identical = 0
    finite = True
    maximum = 0.0
    for x, y in zip(actual.split(1024), reference.split(1024), strict=True):
        xf, yf = x.float(), y.float()
        identical += int((x == y).sum().item())
        finite &= bool((torch.isfinite(xf) & torch.isfinite(yf)).all().item())
        maximum = max(maximum, (xf - yf).abs().max().item())
    result = dict(elements=actual.numel(), identical=identical, finite=finite, max_abs=maximum)
    assert finite and identical == actual.numel(), result
    return result


def reference_samples(output, activation, packed, scales, input_scale, counts):
    nonempty = [i for i, rows in enumerate(counts) if rows]
    experts = [nonempty[0], min(nonempty, key=lambda i: counts[i]),
               max(nonempty, key=lambda i: counts[i]), nonempty[-1]]
    starts = offsets(counts)
    columns = [0, 127, 2048, 4095]
    maximum = 0.0
    for expert in experts:
        row = starts[expert + 1] - 1
        byte = packed[expert, columns, :].int()
        weights = torch.stack((((byte & 15) ^ 8) - 8, ((byte >> 4 & 15) ^ 8) - 8), -1).flatten(1)
        groups = scales[expert].view(K // 512, N, 4)[:, columns, :]
        groups = groups.permute(1, 0, 2).reshape(4, K // 128)
        expected = (weights.float().view(4, K // 128, 128)
                    * activation[row].float().view(1, K // 128, 128)).sum(-1)
        expected = expected.mul(groups.float()).sum(-1).mul(input_scale)
        observed = output[row, columns].float()
        torch.testing.assert_close(observed, expected, rtol=.015, atol=.012)
        maximum = max(maximum, (observed - expected).abs().max().item())
    return dict(elements=16, max_abs=maximum, rtol=.015, atol=.012)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261219)
    parser.add_argument('--rounds', type=int, default=11)
    parser.add_argument('--fixture', type=Path, default=Path(__file__).parent / 'routes.json')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    compiler_module.get_nvrtc_library_path = lambda: os.environ.get(
        'HUMMING_NVRTC_PATH', '/usr/local/cuda/lib64/libnvrtc.so'
    )
    NVRTCCompiler._get_version.cache_clear()
    torch.cuda.init()
    reservation = torch.empty(1, device='cuda')
    for _ in range(60):
        try:
            exclusive()
            break
        except RuntimeError:
            time.sleep(2)
    else:
        exclusive()
    assert reservation.is_cuda
    counts = json.loads(args.fixture.read_text())['M_per_expert']
    assert len(counts) == E and sum(counts) == 40960
    rows = sum(counts)
    torch.manual_seed(args.seed)
    output = torch.full((rows, N), float('nan'), dtype=torch.bfloat16, device='cuda')
    activation = torch.randn((rows, K), dtype=torch.bfloat16, device='cuda').to(torch.float8_e4m3fn)
    packed = torch.randint(-128, 128, (E, N, K // 2), dtype=torch.int8, device='cuda')
    scales = torch.empty((E, K // 512, N * 4), dtype=torch.bfloat16, device='cuda').uniform_(.005, .025)
    input_scale = torch.tensor([.125], dtype=torch.float32, device='cuda')
    weight = packed.bitwise_xor(-120).view(torch.int32)
    weight_scale = scales.view(E, K // 512, N, 4).permute(0, 2, 1, 3).reshape(E, N, K // 128).contiguous()
    layer, tensors = prepare_and_transform_humming_tensors(
        dict(weight=weight, weight_scale=weight_scale), shape_n=N, shape_k=K, num_experts=E,
        weight_schema=HummingWeightSchema(
            b_dtype=dtypes.uint4, bs_dtype=dtypes.bfloat16, weight_scale_group_size=128
        ), input_schema=HummingInputSchema(a_dtype=dtypes.float8e4m3, input_quant_mode='static_tensor'),
        torch_dtype=torch.bfloat16, device=torch.cuda.current_device(),
    )
    del weight, weight_scale
    assert tensors['weight'].shape == (512, 16, 32768)
    assert tensors['weight'].stride() == (524288, 32768, 1)
    assert tensors['weight_scale'].shape == (512, 8, 4096)
    assert tensors['weight_scale'].stride() == (32768, 4096, 1)
    layout = torch.tensor(offsets(counts), dtype=torch.int32, device='cuda')
    compute = ComputeConfig(gemm_type=GemmType.GROUPED_CONTIGUOUS)
    bound_args = dict(inputs=activation, outputs=output, input_scale=input_scale,
                      expert_layout=layout, **tensors)
    native_args = dict(bound_args, layer_config=layer.to_str(), compute_config=compute.to_str(),
                       valid_shape_m=rows, top_k=1, locks=torch.zeros(1024, dtype=torch.int32, device='cuda'))
    fixed = dict(
        mma_type='wgmma', block_shape=[96, 128, 128], warp_shape=[96, 16, 128], num_stages=8,
        num_ctas_per_sm=1, use_warp_spec=True, use_tma=True, use_stream_k=False,
        smem_reuse_mode='none', producer_stage_unroll=1, wgmma_split_issue_wait=True,
        wgmma_use_late_as=False, raster_group_m=1, producer_registers=40, use_tma_c=False,
    )
    configs = [dict(name='fixed96_s8', tune=fixed), dict(name='heuristic', tune=get_heuristics_config(
        layer, shape_m=rows, gemm_type=GemmType.GROUPED_CONTIGUOUS)), dict(
        name='fixed96_bn256_s6', tune=dict(fixed, block_shape=[96, 256, 128], warp_shape=[96, 32, 128],
                                          num_stages=6, consumer_stage_unroll=1))]
    calls = [lambda tuning=json.dumps(c['tune']): ops.humming_gemm(**native_args, tuning_config=tuning)
             for c in configs]
    multi = MultiTileGroupedKernel(layer_config=layer.to_str(), compute_config=compute.to_str())
    for grid in [128, 132]:
        configs.append(dict(name=f'multibm{grid}', grid=grid, stages=6,
                            tile_rows=[32, 48, 64, 80, 96], block_n=256, block_k=128))
        calls.append(multi.bind(**bound_args, grid_size=grid))
    record = dict(seed=args.seed, shape=[rows, N, K], original_trace_configs_reproduced=False,
                  fixture_sha256=hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
                  layer=json.loads(layer.to_str()), compute=json.loads(compute.to_str()),
                  scalar_values=dict(top_k=1, valid_shape_m=rows, should_check_tensor=True),
                  input_scale=.125, layout_dtype=str(layout.dtype), calls_per_graph=1,
                  warmup=10, replays=100, telemetry_before=telemetry(), candidates=[])
    graphs, reference = [], None
    for config, call in zip(configs, calls, strict=True):
        call()
        torch.cuda.synchronize()
        kernel = multi if 'grid' in config else list(HummingKernel._id2kernel.values())[-1]
        config = dict(config, cubin=kernel.kernel_filename,
                      cubin_sha256=hashlib.sha256(Path(kernel.kernel_filename).read_bytes()).hexdigest())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        output.fill_(float('nan'))
        graph.replay()
        torch.cuda.synchronize()
        config['fp32_samples'] = reference_samples(output, activation, packed, scales, input_scale, counts)
        if reference is None:
            reference = output.clone()
        config['check'] = compare(output, reference)
        config['times_us'] = []
        record['candidates'].append(config)
        graphs.append(graph)
        print('Validated', config['name'], flush=True)
    for round_id in range(args.rounds):
        order = range(len(graphs)) if round_id % 2 == 0 else reversed(range(len(graphs)))
        for index in order:
            record['candidates'][index]['times_us'].append(measure(graphs[index]))
        args.output.write_text(json.dumps(record, indent=2))
    for config in record['candidates']:
        config['mean_us'] = statistics.mean(config['times_us'])
    record['telemetry_after'] = telemetry()
    args.output.write_text(json.dumps(record, indent=2))
    print(json.dumps({c['name']: c['mean_us'] for c in record['candidates']}, indent=2))


if __name__ == '__main__':
    with torch.inference_mode():
        main()
