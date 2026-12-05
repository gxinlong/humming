from pathlib import Path
import json,shutil
root=Path('/gxl-workspace/humming_stage_20261205')
d=root/'register_output/include'
shutil.copytree('/gxl-workspace/humming_fixedtile_20261205/imad_slab/humming/include',d,dirs_exist_ok=True)
p=d/'humming/epilogue/smem_writer.cuh';s=p.read_text()
needle='''public:
  Ctx &ctx;
  ArithClass &arith;'''
assert needle in s
s=s.replace(needle,'''public:
  static constexpr bool kDirectOutput = Ctx::kUseWgmma && !Ctx::kUseTmaC && !Ctx::kUseStreamK &&
      Ctx::kIsGroupedContiguousGemm && BlockShape::M == 96 && BlockShape::N == 128 &&
      BlockShape::K == WarpShape::K && Ctx::ElementC::kBits == 16 && !Ctx::kOutputChunkRows;
  uint32_t direct_row = 0, direct_column = 0, direct_row_end = 0;
  CUDA_INLINE void set_direct_output(uint32_t row, uint32_t column, uint32_t row_end) {
    direct_row = row; direct_column = column; direct_row_end = row_end;
  }
  Ctx &ctx;
  ArithClass &arith;''',1)
needle='''      if constexpr (!kUseWgmma) {
        uint32_t sub_row = laneid / 4;'''
assert needle in s
s=s.replace(needle,'''      if constexpr (kDirectOutput) {
        const uint32_t sub_row = (laneid % 4) * 2 + (laneid % 8) / 4;
        const uint32_t row = direct_row + warp_delta_row + 8 * col_8x8block + sub_row;
        const uint32_t column_pair = direct_column / 2 + (n_warp_id / 4) * 32 +
            (n_warp_id % 4 * 2 + row_8x8block) * 4 + laneid / 8;
        constexpr uint32_t output_columns = Ctx::ProblemShape::N - Ctx::PadShape::N;
        if (row < direct_row_end && column_pair * 2 + 1 < output_columns) {
          auto *output = reinterpret_cast<uint32_t *>(const_cast<void *>(ctx.params.c));
          output[row * (output_columns / 2) + column_pair] = val_uint;
        }
        return;
      }

      if constexpr (!kUseWgmma) {
        uint32_t sub_row = laneid / 4;''',1);p.write_text(s)
p=d/'humming/epilogue/pipeline.cuh';s=p.read_text()
s=s.replace('''  void call(uint32_t *regs_c_ptr) {''','''  void call(uint32_t *regs_c_ptr) {
    if constexpr (SmemWriter::kDirectOutput) {
      smem_writer.write(regs_c_ptr, 1, 0);
      return;
    }''',1)
s=s.replace('''    if constexpr (!(Ctx::kUseUmma && SharedStorage::kUseDynamicOutputMap))''','''    if constexpr (SmemWriter::kDirectOutput)
      smem_writer.set_direct_output(m_offset, n_block_id * BlockShape::N, current_shape_m);
    if constexpr (!(Ctx::kUseUmma && SharedStorage::kUseDynamicOutputMap))''',1);p.write_text(s)
cfg=json.loads((root/'harness/retained.json').read_text())[0]
cs=[cfg,dict(cfg,name='legacy_output',tune={**cfg['tune'],'use_tma_c':False})]
for u in [1,4]:
 c=dict(cfg,name=f'register_output_u{u}',include_root=str(d),tune={**cfg['tune'],'use_tma_c':False,'producer_stage_unroll':u})
 cs.append(c);(root/'harness'/f'{c["name"]}.json').write_text(json.dumps([c],indent=2))
(root/'harness/register_output.json').write_text(json.dumps(cs,indent=2))
