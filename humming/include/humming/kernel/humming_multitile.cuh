#pragma once

// The logical scheduler always uses BM96/BN256. All execution paths share the
// same physical storage, mbarrier initialization and persistent ring state.
// Each task uses the smallest supported BM covering its remaining expert rows.
// No task list, cost prefix, global synchronization or BM-switch drain is used.
// Only the documented packed W4A8, scalar input scale contract is supported.
using CommonCtx = Ctx96;
using CommonStorage = CommonCtx::SharedStorage;
using CommonConsumer = ConsumerPipeline<CommonCtx, true>;
static_assert(sizeof(Ctx32::SharedStorage) == sizeof(CommonStorage));
static_assert(sizeof(Ctx48::SharedStorage) == sizeof(CommonStorage));
static_assert(sizeof(Ctx64::SharedStorage) == sizeof(CommonStorage));
static_assert(sizeof(Ctx80::SharedStorage) == sizeof(CommonStorage));

template <class Ctx>
CUDA_INLINE void consume_multitile(int4 *shared_memory, const KernelParams &params,
    CommonConsumer &consumer, uint32_t expert, uint32_t n_block,
    uint32_t end_row, uint32_t offset) {
  using ProblemShape = typename Ctx::ProblemShape;
  using BlockShape = typename Ctx::BlockShape;
  using TuningConfig = typename Ctx::TuningConfig;
  constexpr uint32_t kNumStages = 6;
  constexpr bool kCanOverlapEpilogue = true;
  constexpr auto kSmemReuseMode = SmemReuseMode::NONE;
  using ProducerPipeline = ProducerPipeline<Ctx, true>;
  using MainloopArithmetic = MainloopArithmetic<Ctx>;
  using EpilogueArithmetic = EpilogueArithmetic<Ctx>;
  using MMA = Mma<Ctx, MainloopArithmetic>;
  using Epilogue = EpiloguePipeline<Ctx, MMA, EpilogueArithmetic>;
  using S2RMemoryPipeline = S2RMemoryPipeline<Ctx, MMA, Epilogue>;
  auto &smem = *reinterpret_cast<typename Ctx::SharedStorage *>(shared_memory);
  auto ctx = Ctx(smem, params);
  auto mainloop_arith = MainloopArithmetic();
  auto epilogue_arith = EpilogueArithmetic();
  auto mma = MMA(ctx, mainloop_arith);
  auto epilogue = Epilogue(ctx, epilogue_arith);
  auto s2r_pipe = S2RMemoryPipeline(ctx, mma, epilogue);


  {

    mma.zero_accum();

    uint32_t slice_iters = ProblemShape::K / BlockShape::K;
    epilogue.seek(expert, 0, n_block, end_row, offset);
    epilogue.set_streamk_state(1, 0, 0);
    s2r_pipe.seek(offset);

    consumer.wait_stage<true>(kNumStages);
    s2r_pipe.load_stage_iter<true>(consumer.get_stage_id(0), 0);
    mma.transform_b(0, 0);

    constexpr uint32_t kStaticSliceIters = ProblemShape::K / BlockShape::K;
    const uint32_t num_slice_iters = Ctx::kUseStreamK ? slice_iters : kStaticSliceIters;
    auto consume_stage = [&](uint32_t logical_stage_id, uint32_t slice_iter) {
      const uint32_t stage_id = consumer.get_stage_id(logical_stage_id);

      PRAGMA_UNROLL
      for (uint32_t warp_iter_id = 0; warp_iter_id < Ctx::kWarpIters; warp_iter_id++) {
        // Keep register operands live until wait_and_promote while prefetching
        // the next stage/fragment and delaying scale loads until promotion.
        if constexpr (Ctx::kWgmmaSplitIssueWait)
          mma.issue(stage_id, warp_iter_id);
        else if constexpr (Ctx::kWarpIters == 1)
          mma.run(stage_id, warp_iter_id);
        if (warp_iter_id == Ctx::kWarpIters - 1 && slice_iter + 1 < num_slice_iters) {
          consumer.wait_stage((stage_id + 1) % kNumStages);
        }
        if constexpr (!Ctx::kUseWgmma) {
          if (warp_iter_id == Ctx::kWarpIters - 1) {
            if constexpr (Ctx::kWarpIters > 1 && ProducerPipeline::kHasStageTmaMBarrier)
              asm volatile("fence.acq_rel.cta;" ::
                               : "memory");
            consumer.arrive(stage_id);
          }
        }
        const bool use_late_scale_prefetch = Ctx::kUseWgmmaLateScalePrefetch && warp_iter_id == Ctx::kWarpIters - 1;
        const bool has_next_fragment = warp_iter_id + 1 < Ctx::kWarpIters || slice_iter + 1 < num_slice_iters;
        if (has_next_fragment) {
          if (use_late_scale_prefetch)
            s2r_pipe.load_stage_iter_data(stage_id, warp_iter_id + 1);
          else
            s2r_pipe.load_stage_iter(stage_id, warp_iter_id + 1);
        }
        if constexpr (Ctx::kWgmmaSplitIssueWait)
          mma.wait_and_promote(stage_id, warp_iter_id);
        else if constexpr (Ctx::kWarpIters > 1)
          mma.run(stage_id, warp_iter_id);
        if (has_next_fragment) {
          if (use_late_scale_prefetch)
            s2r_pipe.load_stage_iter_scales(stage_id, warp_iter_id + 1);
          mma.transform_b(
              ((warp_iter_id + 1) % Ctx::kWarpIters) % 2,
              (warp_iter_id + 1) % Ctx::kWarpIters);
        }
        if constexpr (Ctx::kUseWgmma) {
          if (warp_iter_id == Ctx::kWarpIters - 1) consumer.arrive(stage_id);
        }
      }
    };

    constexpr uint32_t kStageCycleIters = ProducerPipeline::kUseContinuousRing ? MIN(kNumStages, kStaticSliceIters) : kNumStages;
    const uint32_t num_full_stage_cycles = num_slice_iters / kStageCycleIters;
    for (uint32_t cycle_id = 0; cycle_id < num_full_stage_cycles; cycle_id++) {
      unroll_for<0, kStageCycleIters, TuningConfig::kConsumerStageUnroll>([&](uint32_t stage_id) {
        consume_stage(stage_id, cycle_id * kStageCycleIters + stage_id);
      });
    }
    const uint32_t tail_stage_iters = num_slice_iters % kStageCycleIters;
    unroll_for<0, kStageCycleIters, TuningConfig::kConsumerStageUnroll>([&](uint32_t stage_id) {
      if (stage_id < tail_stage_iters) {
        consume_stage(stage_id, num_full_stage_cycles * kStageCycleIters + stage_id);
      }
    });


    consumer.wait_channel();
    s2r_pipe.load_channel(0);

    if constexpr (kCanOverlapEpilogue) consumer.arrive(kNumStages);
    epilogue.call(mma.final_regs_c_as_ptr());
    // Separate output storage is drained at the next epilogue entry, before reuse.
    if constexpr (TuningConfig::kUseTmaC && kSmemReuseMode != SmemReuseMode::NONE) tma_wait_store_group<0, true>();
    if constexpr (!kCanOverlapEpilogue) consumer.arrive(kNumStages);
    if constexpr (Ctx::kIsIndexedGemm) ctx.row_index_buffer ^= 1;
  }
}

struct MultiAMaps {
  CUtensorMap maps[MultiTilePolicy::kNumTiles];
};
CUDA_INLINE uint32_t pick_bm(uint32_t remaining) {
  return MultiTilePolicy::select(remaining);
}
extern "C" __constant__ uint32_t MIXED_SMEM_SIZE = sizeof(CommonStorage);
extern "C" __global__ __launch_bounds__(384, 1) void humming_multitile(
    const __grid_constant__ MultiAMaps A, const __grid_constant__ CUtensorMap B,
    void *C, const void *AS, const __grid_constant__ CUtensorMap BS,
    const uint32_t *expert_layout, uint32_t shape_m, bool wide) {
  extern __shared__ int4 shared_memory[];
  auto &smem = *reinterpret_cast<CommonStorage *>(shared_memory);
  const KernelParams params{shape_m, 0, wide, &A.maps[4], &B, AS, nullptr, &BS, nullptr, nullptr, C, nullptr, nullptr, nullptr, nullptr, expert_layout, nullptr, nullptr};
  using Ctx = CommonCtx;
  using ProblemShape = Ctx::ProblemShape;
  using BlockShape = Ctx::BlockShape;
  using ProducerPipeline = ProducerPipeline<Ctx, true>;
  constexpr uint32_t kNumStages = 6;
  constexpr bool kUsePdl = false;
  bool pdl_waited = false;
  auto ctx = Ctx(smem, params);
  auto scheduler = Scheduler<Ctx>(ctx);
  if (ctx.is_load_thread()) ProducerPipeline::init_mbarrier(ctx);
  mbarrier_init_sync<false>();
  if (ctx.is_load_thread()) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::
                     : "memory");
    auto producer = ProducerPipeline(ctx);
    if constexpr (Ctx::kIsIndexedGemm) producer.wait_math_epilogue();
    while (scheduler.get_next_block()) {

      uint32_t &slice_iters = scheduler.slice_iters;

      uint32_t bm = pick_bm(scheduler.current_shape_m - scheduler.m_offset);
      producer.actual_rows = bm;
      uint32_t map_index = bm == MultiTilePolicy::kRows[0] ? 0 : (bm - MultiTilePolicy::kRows[0]) / (MultiTilePolicy::kRows[1] - MultiTilePolicy::kRows[0]);
      producer.loader_a.tensor_map_ptr = &A.maps[map_index];
      producer.seek(scheduler.expert_id, scheduler.m_block_id, scheduler.n_block_id, scheduler.k_block_id, scheduler.current_shape_m, scheduler.m_offset);
      if constexpr (!Ctx::kIsIndexedGemm) {
        producer.prefetch_stage();
        producer.wait_math_epilogue();
      }
      if constexpr (kUsePdl) {
        if (!pdl_waited) {
          griddepcontrol_wait();
          if (threadIdx.x == Ctx::kLoadThreadOffset) griddepcontrol_launch_dependents();
          pdl_waited = true;
        }
      }
      producer.wait_stage(0, ProducerPipeline::kUseContinuousRing);
      producer.load_stage<true, true>(0);
      unroll_for<1, MAX(kNumStages - 1, 2), TuningConfig::kProducerStageUnroll>([&](uint32_t stage_id) {
        producer.wait_stage(stage_id, ProducerPipeline::kUseContinuousRing && stage_id < slice_iters);
        producer.load_stage(stage_id, stage_id < slice_iters);
      });

      constexpr uint32_t kStaticSliceIters = ProblemShape::K / BlockShape::K;
      const uint32_t num_slice_iters = Ctx::kUseStreamK ? slice_iters : kStaticSliceIters;
      auto produce_stage = [&](uint32_t stage_id, uint32_t slice_iter) {
        const uint32_t remaining_iters = num_slice_iters - slice_iter;
        if (remaining_iters == 1) producer.load_channel();
        const bool has_next_stage = kNumStages == 2 ? remaining_iters > kNumStages : remaining_iters >= kNumStages;
        producer.wait_stage(stage_id, !ProducerPipeline::kUseContinuousRing || has_next_stage);
        if constexpr (kNumStages == 2) {
          producer.load_stage(stage_id, has_next_stage);
        } else {
          producer.load_stage(stage_id + kNumStages - 1, has_next_stage);
        }
      };

      const uint32_t num_full_stage_cycles = num_slice_iters / kNumStages;
      for (uint32_t cycle_id = 0; cycle_id < num_full_stage_cycles; cycle_id++) {
        unroll_for<0, kNumStages, TuningConfig::kProducerStageUnroll>([&](uint32_t stage_id) {
          produce_stage(stage_id, cycle_id * kNumStages + stage_id);
        });
      }
      const uint32_t tail_stage_iters = num_slice_iters % kNumStages;
      unroll_for<0, kNumStages, TuningConfig::kProducerStageUnroll>([&](uint32_t stage_id) {
        if (stage_id < tail_stage_iters) {
          produce_stage(stage_id, num_full_stage_cycles * kNumStages + stage_id);
        }
      });
      if constexpr (Ctx::kIsIndexedGemm) {
        ctx.row_index_buffer ^= 1;
        producer.wait_math_epilogue();
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::
                     : "memory");
    CommonConsumer consumer(ctx);
    consumer.arrive(6);
    while (scheduler.get_next_block()) {
      switch (pick_bm(scheduler.current_shape_m - scheduler.m_offset)) {
        case 32: consume_multitile<Ctx32>(shared_memory, params, consumer, scheduler.expert_id, scheduler.n_block_id, scheduler.current_shape_m, scheduler.m_offset); break;
        case 48: consume_multitile<Ctx48>(shared_memory, params, consumer, scheduler.expert_id, scheduler.n_block_id, scheduler.current_shape_m, scheduler.m_offset); break;
        case 64: consume_multitile<Ctx64>(shared_memory, params, consumer, scheduler.expert_id, scheduler.n_block_id, scheduler.current_shape_m, scheduler.m_offset); break;
        case 80: consume_multitile<Ctx80>(shared_memory, params, consumer, scheduler.expert_id, scheduler.n_block_id, scheduler.current_shape_m, scheduler.m_offset); break;
        case 96: consume_multitile<Ctx96>(shared_memory, params, consumer, scheduler.expert_id, scheduler.n_block_id, scheduler.current_shape_m, scheduler.m_offset); break;
      }
    }
  }
  __syncthreads();
}
