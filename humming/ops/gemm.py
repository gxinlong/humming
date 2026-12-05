import json

import torch
from torch._subclasses.fake_tensor import FakeTensor

from humming import dtypes
from humming.kernel.humming import HummingKernel
from humming.ops.launcher import launch_kernel
from humming.ops.utils import _should_use_torch_op, init_humming_launcher, register_op


@torch.compiler.assume_constant_result
def _get_humming_gemm_output_meta(layer_config: str, compute_config: str | None):
    layer_obj = json.loads(layer_config)
    compute_obj = json.loads(compute_config or "{}")
    shape_n = int(layer_obj["shape_n"]) - int(layer_obj.get("pad_shape_n", 0))
    c_dtype = dtypes.DataType.from_str(layer_obj["c_dtype"])
    output_dtype = dtypes.torch_dtype_map[c_dtype]
    return shape_n, output_dtype, compute_obj.get("gemm_type") == "indexed"


@register_op("humming::prepare_kernels")
def _prepare_kernels_op(
    device_guard: torch.Tensor,
    layer_config: str,
    compute_config: str | None = None,
    tuning_config: str | None = None,
) -> torch.Tensor:
    device = device_guard.device
    if isinstance(device_guard, FakeTensor):
        with torch.cuda.device(device):
            init_humming_launcher()
            _, _, tuning_obj = HummingKernel._resolve_configs(
                layer_config,
                compute_config,
                tuning_config,
                device,
            )
        num_configs = len(tuning_obj) if isinstance(tuning_obj, list) else 1
        return torch.empty((num_configs * 4,), dtype=torch.int64, device="cpu")

    return HummingKernel.prepare_kernels(layer_config, compute_config, tuning_config, device)


def humming_gemm(
    *,
    layer_config: str,
    inputs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor | None = None,
    compute_config: str | None = None,
    tuning_config: str | None = None,
    input_scale: torch.Tensor | None = None,
    input_scale_2: torch.Tensor | None = None,
    zero_point: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    outputs: torch.Tensor | None = None,
    sorted_ids: torch.Tensor | None = None,
    expert_ids: torch.Tensor | None = None,
    num_tokens_padded: torch.Tensor | None = None,
    expert_layout: torch.Tensor | None = None,
    locks: torch.Tensor | None = None,
    top_k: int = 1,
    valid_shape_m: int = 0,
) -> torch.Tensor:
    """Run GEMM with FP8 input group scales packed four per int32.

    The layer configuration determines the numerical scale format. Packed scales
    have shape (rows, packed_groups), or (packed_groups, padded_rows) for m-major.
    """
    use_ops = _should_use_torch_op(inputs)
    if use_ops:
        if outputs is None:
            shape_n, output_dtype, is_indexed = _get_humming_gemm_output_meta(layer_config, compute_config)
            shape_m = inputs.size(0) * (top_k if is_indexed else 1)
            outputs = inputs.new_empty((shape_m, shape_n), dtype=output_dtype)
        configs = torch.ops.humming.prepare_kernels(inputs, layer_config, compute_config, tuning_config)
    else:
        configs = _prepare_kernels_op(inputs, layer_config, compute_config, tuning_config)

    return launch_kernel(
        configs=configs,
        inputs=inputs,
        weight=weight,
        weight_scale=weight_scale,
        weight_scale_2=weight_scale_2,
        input_scale=input_scale,
        input_scale_2=input_scale_2,
        zero_point=zero_point,
        bias=bias,
        outputs=outputs,
        sorted_ids=sorted_ids,
        expert_ids=expert_ids,
        num_tokens_padded=num_tokens_padded,
        expert_layout=expert_layout,
        locks=locks,
        top_k=top_k,
        valid_shape_m=valid_shape_m,
    )


def humming_gemm_bucketed(
    *,
    tuning_configs: list[dict],
    streams: list[torch.cuda.Stream] | None = None,
    **kwargs,
) -> torch.Tensor:
    """Run contiguous grouped GEMM with a tile configuration per expert-size range.

    The inclusive ranges must partition all positive expert sizes. Each kernel
    reads the current device expert layout and writes only its assigned experts.
    Pass pre-created streams to overlap independent buckets inside CUDA Graphs.
    Subsequent work on the caller stream waits for every bucket to finish.
    """
    if kwargs.get("outputs") is None:
        raise ValueError("bucketed GEMM requires a preallocated outputs tensor")
    if kwargs.get("tuning_config") is not None:
        raise ValueError("pass tuning_configs instead of tuning_config")
    kwargs.pop("tuning_config", None)
    compute = json.loads(kwargs.get("compute_config") or "{}")
    if compute.get("gemm_type") != "grouped_contiguous":
        raise ValueError("bucketed GEMM requires grouped_contiguous compute configuration")
    if not tuning_configs:
        raise ValueError("at least one expert bucket is required")
    next_min = 1
    for tuning in tuning_configs:
        lower = tuning.get("expert_min_tokens", 0)
        upper = tuning.get("expert_max_tokens", 2147483647)
        if type(lower) is not int or type(upper) is not int:
            raise ValueError("expert bucket bounds must be integers")
        if lower != next_min or not lower <= upper <= 2147483647:
            raise ValueError("expert buckets must partition [1, INT32_MAX] without gaps or overlap")
        if tuning.get("use_stream_k", True):
            raise ValueError("bucketed GEMM requires use_stream_k=False")
        next_min = upper + 1
    if next_min != 2147483648:
        raise ValueError("the final expert bucket must include INT32_MAX")
    tuning_strings = [json.dumps(tuning) for tuning in tuning_configs]
    if streams is None:
        for tuning in tuning_strings:
            humming_gemm(**kwargs, tuning_config=tuning)
    else:
        if len(streams) != len(tuning_configs):
            raise ValueError("provide one CUDA stream per expert bucket")
        device = kwargs["inputs"].device
        if any(stream.device != device for stream in streams):
            raise ValueError("bucket streams must use the inputs device")
        current = torch.cuda.current_stream(device)
        for stream in streams:
            stream.wait_stream(current)
        try:
            for tuning, stream in zip(tuning_strings, streams, strict=True):
                with torch.cuda.stream(stream):
                    humming_gemm(**kwargs, tuning_config=tuning)
        finally:
            for stream in streams:
                current.wait_stream(stream)
    return kwargs["outputs"]
