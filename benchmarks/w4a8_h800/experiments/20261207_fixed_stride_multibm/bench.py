"""Paired complete-call timing for the retained and fixed-stride multi-BM paths."""
import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from humming import dtypes, ops
from humming.config import ComputeConfig, GemmType
from humming.kernel.multitile import MultiTileGroupedKernel
from humming.schema import HummingInputSchema, HummingWeightSchema
from humming.transform import prepare_and_transform_humming_tensors


def exclusive():
    uuid = 'GPU-' + str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')
    text = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True
    )
    pids = [int(pid) for device, pid in csv.reader(text.splitlines()) if device.strip() == uuid]
    if pids != [os.getpid()]:
        raise RuntimeError(f'GPU is not exclusive: {pids}; no foreign process was stopped')


def measure(graph):
    exclusive()
    for _ in range(10):
        graph.replay()
    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    begin.record()
    for _ in range(100):
        graph.replay()
    end.record()
    end.synchronize()
    exclusive()
    return begin.elapsed_time(end) * 10


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261217)
    parser.add_argument('--rounds', type=int, default=9)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    archive = Path(__file__).resolve().parents[2] / 'stages/05_stage_timing/harness'
    sys.path.insert(0, str(archive))
    # Reuse the supplied workload construction; only Humming kernels are called.
    from bench_graph import make_inputs

    torch.cuda.init()
    reservation = torch.empty(1, device="cuda")
    for _ in range(60):
        try:
            exclusive()
            break
        except RuntimeError:
            time.sleep(2)
    else:
        exclusive()
    assert reservation.is_cuda
    fixture = archive / 'gate_up_pp0_layer6.json'
    workload = json.loads(fixture.read_text())
    inputs, starts = make_inputs(workload, args.seed)
    output, activation, packed, input_scale, scales = inputs[:5]
    weight = packed.bitwise_xor(-120).view(torch.int32)
    weight_scale = scales.view(512, 8, 2048, 4).permute(0, 2, 1, 3).reshape(512, 2048, 32).contiguous()
    layer, tensors = prepare_and_transform_humming_tensors(
        dict(weight=weight, weight_scale=weight_scale), shape_n=2048, shape_k=4096, num_experts=512,
        weight_schema=HummingWeightSchema(
            b_dtype=dtypes.uint4, bs_dtype=dtypes.bfloat16, weight_scale_group_size=128
        ),
        input_schema=HummingInputSchema(a_dtype=dtypes.float8e4m3, input_quant_mode='static_tensor'),
        torch_dtype=torch.bfloat16, device=torch.cuda.current_device(),
    )
    compute = ComputeConfig(gemm_type=GemmType.GROUPED_CONTIGUOUS)
    offsets = torch.tensor(starts + [activation.shape[0]], dtype=torch.int64, device='cuda')
    bound_args = dict(inputs=activation, outputs=output, input_scale=input_scale,
                      expert_layout=offsets, **tensors)
    tuning = dict(
        mma_type='wgmma', block_shape=[96, 128, 128], warp_shape=[96, 16, 128], num_stages=8,
        num_ctas_per_sm=1, use_warp_spec=True, use_tma=True, use_stream_k=False,
        smem_reuse_mode='none', producer_stage_unroll=1, wgmma_split_issue_wait=True,
        wgmma_use_late_as=False, raster_group_m=1, producer_registers=40, use_tma_c=False,
    )
    native_args = dict(bound_args, layer_config=layer.to_str(), compute_config=compute.to_str(),
                       tuning_config=json.dumps(tuning), valid_shape_m=activation.shape[0])
    if library := os.environ.get("HUMMING_NVRTC_PATH"):
        import humming.jit.compiler as compiler

        def nvrtc_library():
            return library

        compiler.get_nvrtc_library_path = nvrtc_library
    kernel = MultiTileGroupedKernel(layer_config=layer.to_str(), compute_config=compute.to_str())
    calls = [lambda: ops.humming_gemm(**native_args)]
    calls.extend(kernel.bind(**bound_args, grid_size=grid) for grid in [128, 132])
    names = ['retained96_s8', 'multibm128', 'multibm132']
    graphs, reference = [], None
    for call in calls:
        call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        output.fill_(float('nan'))
        graph.replay()
        torch.cuda.synchronize()
        if reference is None:
            reference = output.clone()
        elif not torch.equal(reference, output):
            raise AssertionError('Multi-BM output differs from Humming')
        graphs.append(graph)
    times = {name: [] for name in names}
    for round_id in range(args.rounds):
        order = range(3) if round_id % 2 == 0 else reversed(range(3))
        for index in order:
            times[names[index]].append(measure(graphs[index]))
    result = dict(seed=args.seed, fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
                  warmup=10, replays=100, calls_per_graph=1, bitwise=True, paired_times_us=times,
                  mean_us={name: statistics.mean(values) for name, values in times.items()},
                  cubin=kernel.kernel_filename,
                  cubin_sha256=hashlib.sha256(Path(kernel.kernel_filename).read_bytes()).hexdigest())
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result['mean_us'], indent=2))


if __name__ == '__main__':
    main()
