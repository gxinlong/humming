"""Opt-in SM90 grouped W4A8 kernel with one launch and fixed-stride GPU scheduling.

Supported contracts are the measured 512-expert gate/up (N=2048, K=4096)
and Down (N=4096, K=1024) workloads. Routing and input rows may change at runtime.
Prepare and bind outside CUDA Graph capture, then capture the bound call.
"""

import ctypes
import dataclasses
import json
from typing import ClassVar

import cuda.bindings.driver as driver
import torch

from humming.jit.runtime import KernelRuntime
from humming.kernel.humming import HummingKernel

TILE_ROWS = (32, 48, 64, 80, 96)
NUM_STAGES = 6


class _CodeOnlyKernel(HummingKernel):
    """Reuse Humming's type/config validation and instruction generation."""

    def prepare(self):
        pass

    def register_kernel(self):
        pass


@dataclasses.dataclass(kw_only=True)
class MultiTileGroupedKernel(KernelRuntime):
    name: ClassVar[str] = "humming_multitile"
    disable_fast_math: ClassVar[bool] = True
    layer_config: str
    compute_config: str

    def init_kernel(self):
        layer = json.loads(self.layer_config)
        compute = json.loads(self.compute_config)
        shape_n, shape_k = layer.get("shape_n"), layer.get("shape_k")
        if (shape_n, shape_k) not in ((2048, 4096), (4096, 1024)):
            raise ValueError("Supported (N, K) pairs are (2048, 4096) and (4096, 1024)")
        expected = dict(
            sm_version=90,
            shape_n=shape_n,
            shape_k=shape_k,
            num_experts=512,
            pad_shape_n=0,
            pad_shape_k=0,
            b_dtype="uint4",
            a_dtype="float8e4m3",
            c_dtype="bfloat16",
            bs_dtype="bfloat16",
            as_dtype="float32",
            input_quant_mode="static_tensor",
            input_scale_group_size=0,
            weight_scale_group_size=128,
            weight_scale_group_size_n=0,
            weight_scale_type="group",
            weight_scale_2_type="none",
            use_int_weight_scale=False,
            use_fused_e8m0_scale=False,
            has_zero_point=False,
            is_fp_zero_point=False,
            has_bias=False,
            use_packed_k_layout=True,
        )
        expected_compute = dict(
            use_f16_accum=False,
            use_batch_invariant=False,
            use_m_major_input_scale=False,
            gemm_type="grouped_contiguous",
        )
        if layer != expected or compute != expected_compute or self.sm_version != 90:
            raise ValueError("MultiTileGroupedKernel requires a documented SM90 W4A8 contract")

        self.shape_n, self.shape_k = shape_n, shape_k

        kernels = {}
        for rows in TILE_ROWS:
            kernels[rows] = _CodeOnlyKernel(
                **layer,
                **compute,
                mma_type="wgmma",
                block_shape=[rows, 256, 128],
                warp_shape=[rows, 32, 128],
                num_stages=NUM_STAGES,
                num_ctas_per_sm=1,
                use_warp_spec=True,
                use_tma=True,
                use_stream_k=False,
                smem_reuse_mode="none",
                producer_stage_unroll=1,
                consumer_stage_unroll=1,
                wgmma_split_issue_wait=True,
                wgmma_use_late_as=False,
                raster_group_m=1,
                producer_registers=40,
                use_tma_c=False,
            )
        parts = [f"#define HUMMING_MULTI_BM_MAX_ROWS {TILE_ROWS[-1]}\n", kernels[96].code]
        for rows in TILE_ROWS:
            op = kernels[rows]
            parts.append(
                f"class MultiMma{rows} {{ public: using ElementB = {op.mma_b_dtype.to_cpp_str()};\n"
                f"{op.mma_op_class.to_cpp_str()}\n}};\n"
                f"using Ctx{rows} = KernelContext<MultiMma{rows},Shape<0,{shape_n},{shape_k}>,"
                f"Shape<{rows},256,128>,Shape<{rows},32,128>,Shape<0,0,0>,"
                "Float8E4M3,UInt4,BFloat16,BFloat16,LayerConfig,ComputeConfig,TuningConfig>;\n"
            )
        # Generate the device policy from the same tuple used to encode A maps.
        rows_cpp = ",".join(str(rows) for rows in TILE_ROWS)
        selection = "".join(
            f"remaining <= kRows[{index}] ? kRows[{index}] : "
            for index in range(len(TILE_ROWS) - 1)
        ) + f"kRows[{len(TILE_ROWS) - 1}]"
        parts.append(
            "struct MultiTilePolicy {\n"
            f"static constexpr uint32_t kRows[] = {{{rows_cpp}}};\n"
            f"static constexpr uint32_t kNumTiles = {len(TILE_ROWS)};\n"
            "CUDA_INLINE static uint32_t select(uint32_t remaining) {\n"
            f"return {selection};\n}}\n}};\n"
        )
        parts.append("#include <humming/kernel/humming_multitile.cuh>\n")
        self.code = "\n".join(parts)
        self.kernel_expr = self.name
        self.prepare()

    def bind(self, *, inputs, outputs, input_scale, weight, weight_scale, expert_layout, grid_size=128):
        """Bind transformed Humming tensors; offsets remain GPU-resident and mutable.

        The caller supplies monotonic offsets starting at zero and ending at M.
        Device contents are deliberately not copied to the CPU for validation.
        Keep the bound call alive for the lifetime of any graph capturing it.
        """
        return _BoundMultiTile(
            self, inputs, outputs, input_scale, weight, weight_scale, expert_layout, grid_size
        )


class _AlignedStorage:
    def __init__(self, size):
        self.buffer = ctypes.create_string_buffer(size + 64)
        self.pointer = (ctypes.addressof(self.buffer) + 63) & ~63


def _check(status):
    if status:
        raise RuntimeError(f"CUDA driver error {status}")


def _driver_function(library, name, argument_types):
    function = getattr(library, name)
    function.argtypes = argument_types
    function.restype = ctypes.c_int
    return function


class _BoundMultiTile:
    def __init__(self, kernel, inputs, outputs, input_scale, weight, weight_scale, expert_layout, grid_size):
        tensors = (inputs, outputs, input_scale, weight, weight_scale, expert_layout)
        shape_n, shape_k = kernel.shape_n, kernel.shape_k
        device = inputs.device
        if device.type != "cuda" or any(t.device != device or not t.is_contiguous() for t in tensors):
            raise ValueError("All bound tensors must be contiguous and on the same CUDA device")
        if inputs.ndim != 2 or inputs.shape[1] != shape_k:
            raise ValueError(f"Expected inputs of shape [M, {shape_k}]")
        rows = inputs.shape[0]
        # Task IDs and offsets use uint32; include worst-case expert padding.
        if rows == 0 or (rows + 512 * 95) * (shape_n // 256) >= 2**32:
            raise ValueError("Input rows exceed the supported task-index range")
        expected = (
            (outputs, (rows, shape_n), torch.bfloat16),
            (weight, (512, shape_k // 64, shape_n * 8), torch.int32),
            (weight_scale, (512, shape_k // 128, shape_n), torch.bfloat16),
        )
        if inputs.dtype != torch.float8_e4m3fn:
            raise ValueError("Expected float8_e4m3fn inputs")
        if any(tuple(t.shape) != shape or t.dtype != dtype for t, shape, dtype in expected):
            raise ValueError("Output/weight tensors do not match the transformed Humming layout")
        if input_scale.numel() != 1 or input_scale.dtype != torch.float32:
            raise ValueError("Expected one float32 input scale")
        if expert_layout.shape != (513,) or expert_layout.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected 513 int32/int64 expert offsets")

        self.kernel, self.tensors, self.device = kernel, tensors, device
        self.library = ctypes.CDLL("libcuda.so.1")
        pointer, u32, u64 = ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint64
        encode = _driver_function(
            self.library,
            "cuTensorMapEncodeTiled",
            [
                pointer,
                ctypes.c_int,
                u32,
                pointer,
                ctypes.POINTER(u64),
                ctypes.POINTER(u64),
                ctypes.POINTER(u32),
                ctypes.POINTER(u32),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ],
        )

        def tensor_map(tensor, shape, strides, box, dtype, swizzle=0):
            storage = _AlignedStorage(128)
            rank = len(shape)
            _check(
                encode(
                    storage.pointer,
                    int(dtype),
                    rank,
                    tensor.data_ptr(),
                    (u64 * rank)(*shape),
                    (u64 * (rank - 1))(*strides),
                    (u32 * rank)(*box),
                    (u32 * rank)(*[1] * rank),
                    0,
                    swizzle,
                    0,
                    0,
                )
            )
            return storage

        with torch.cuda.device(device):
            function = kernel.load_cubin()
            self.context = kernel.current_context()
            module = kernel._context_kernels[self.context][0]
            get_global = _driver_function(
                self.library,
                "cuModuleGetGlobal_v2",
                [
                    ctypes.POINTER(u64),
                    ctypes.POINTER(ctypes.c_size_t),
                    pointer,
                    ctypes.c_char_p,
                ],
            )
            copy_to_host = _driver_function(self.library, "cuMemcpyDtoH_v2", [pointer, u64, ctypes.c_size_t])
            address, size, shared_bytes = u64(), ctypes.c_size_t(), u32()
            _check(get_global(ctypes.byref(address), ctypes.byref(size), int(module), b"MIXED_SMEM_SIZE"))
            _check(copy_to_host(ctypes.byref(shared_bytes), address, 4))
            self.shared_bytes = shared_bytes.value
            _check(
                driver.cuFuncSetAttribute(
                    function,
                    driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    self.shared_bytes,
                )[0]
            )
            _check(
                driver.cuFuncSetAttribute(
                    function,
                    driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                )[0]
            )
            self.function = int(function)
            sm_count = torch.cuda.get_device_properties(device).multi_processor_count
            if type(grid_size) is not int or grid_size not in (128, 132) or grid_size > sm_count:
                raise ValueError("grid_size must be 128 or 132 and fit the device SM count")
            self.grid = grid_size
            activation_maps = _AlignedStorage(128 * len(TILE_ROWS))
            for index, tile_rows in enumerate(TILE_ROWS):
                descriptor = tensor_map(
                    inputs,
                    [shape_k, rows],
                    [shape_k],
                    [128, tile_rows],
                    driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
                    3,
                )
                ctypes.memmove(activation_maps.pointer + index * 128, descriptor.pointer, 128)
            weight_map = tensor_map(
                weight,
                [64, shape_n // 8, 512 * shape_k // 64],
                [256, shape_n * 32],
                [64, 32, 2],
                driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_INT32,
            )
            scale_map = tensor_map(
                weight_scale,
                [16, shape_n // 16, 512 * shape_k // 128],
                [32, shape_n * 2],
                [16, 16, 1],
                driver.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
            )

        self.maps = (activation_maps, weight_map, scale_map)
        self.values = (
            pointer(outputs.data_ptr()),
            pointer(input_scale.data_ptr()),
            pointer(expert_layout.data_ptr()),
            u32(rows),
            ctypes.c_bool(expert_layout.dtype == torch.int64),
        )
        output_ptr, scale_ptr, layout_ptr, row_count, wide_layout = self.values
        self.arguments = (pointer * 8)(
            activation_maps.pointer,
            weight_map.pointer,
            ctypes.addressof(output_ptr),
            ctypes.addressof(scale_ptr),
            scale_map.pointer,
            ctypes.addressof(layout_ptr),
            ctypes.addressof(row_count),
            ctypes.addressof(wide_layout),
        )
        self.launch = _driver_function(
            self.library,
            "cuLaunchKernel",
            [
                pointer,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                u32,
                pointer,
                ctypes.POINTER(pointer),
                pointer,
            ],
        )

    def __call__(self):
        with torch.cuda.device(self.device):
            if self.kernel.current_context() != self.context:
                raise RuntimeError("Rebind MultiTileGroupedKernel after changing the CUDA context")
            stream = torch.cuda.current_stream(self.device).cuda_stream
            _check(
                self.launch(
                    self.function, self.grid, 1, 1, 384, 1, 1, self.shared_bytes, stream, self.arguments, None
                )
            )
        return self.tensors[1]
