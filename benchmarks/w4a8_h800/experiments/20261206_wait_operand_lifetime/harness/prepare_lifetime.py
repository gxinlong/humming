"""Isolate wait operand constraints without changing production headers."""
import json
import shutil
from pathlib import Path

repo = Path('/gxl-workspace/github/humming')
work = Path('/gxl-workspace/humming_lifetime_20261206')
assert not work.exists()
for name in ['harness', 'results', 'analysis', 'artifacts']:
    (work / name).mkdir(parents=True, exist_ok=True)
old = Path('/gxl-workspace/humming_stage_20261205/harness')
for name in ['bench_stage.py', 'bench_graph.py', 'gate_up_pp0_layer6.json', 'paired.json']:
    shutil.copy2(old / name, work / 'harness' / name)
shutil.copytree(repo / 'humming/include', work / 'base/include')
generator = (old / 'make_b_prefetch.py').read_text()
generator = generator.replace("root=Path('/gxl-workspace/humming_stage_20261205')", f"root=Path('{work}')")
generator = generator.replace("'/gxl-workspace/humming_fixedtile_20261205/imad_slab/humming/include'", f"'{work}/base/include'")
generator = generator.replace('([1] if os.environ.get(\'PREFETCH_PROBE\') else [1,2,4])', '[1]')
tune = json.loads((repo / 'benchmarks/w4a8_h800/configs/recommended_tuning.json').read_text())
control = dict(name='retained_vector_output', include_root=str(work / 'base/include'), tune=tune)
(work / 'harness/legacy_output_final.json').write_text(json.dumps([control], indent=2) + '\n')
(work / 'harness/make_b_prefetch.py').write_text(generator)
exec(compile(generator, str(work / 'harness/make_b_prefetch.py'), 'exec'), {})
configs = [control]
configs += [dict(control, name='unforced_prefetch', include_root=str(work / 'b_prefetch_1/include'))]
for variant in ['wait_tied', 'wait_tied_predicate']:
    dest = work / variant / 'include'
    shutil.copytree(work / 'b_prefetch_1/include', dest)
    path = dest / 'humming/mma/wgmma.cuh'
    source = path.read_text().replace(
        'void wait_and_promote(uint32_t stage_id, uint32_t iter_id) {',
        'void wait_and_promote(uint32_t stage_id, uint32_t iter_id, bool has_prefetch = false) {', 1)
    current = [f'regs_b[0][0][{k}][{r}]' for k in range(4) for r in range(4)]
    following = [f'regs_b[1][0][0][{r}]' for r in range(4)]
    outputs = ', '.join(f'"+r"({r})' for r in current)
    inputs = ', '.join(f'"r"({r})' for r in following)
    if variant == 'wait_tied':
        code = 'wgmma.wait_group.sync.aligned 0;'
    else:
        code = ('{ .reg .b32 ready; .reg .pred p; '
                'or.b32 ready, %16, %17; or.b32 ready, ready, %18; '
                'or.b32 ready, ready, %19; setp.ne.u32 p, ready, 0xffffffff; '
                '@p wgmma.wait_group.sync.aligned 0; }')
    replacement = f'''    if (has_prefetch) {{
      // Bind current register-operand lifetime to the completion instruction.
      // Next operands are separate inputs; the predicate variant also creates
      // a real PTX dependency on their completed conversion.
      static_assert(kSlabPipeline && kNumKSlabs == 4);
      asm volatile("{code}" : {outputs} : {inputs} : "memory");
    }} else {{
      wgmma_wait<0>();
    }}'''
    assert '    wgmma_wait<0>();' in source
    source = source.replace('    wgmma_wait<0>();', replacement, 1)
    path.write_text(source)
    path = dest / 'humming/kernel/humming_ws.cuh'
    source = path.read_text().replace('mma.wait_and_promote(stage_id, warp_iter_id);',
                                    'mma.wait_and_promote(stage_id, warp_iter_id, has_next_fragment);', 1)
    path.write_text(source)
    for level in [10, 0]:
        configs.append(dict(control, name=f'{variant}_r{level}', include_root=str(dest),
                            register_usage_level=level))
(work / 'harness/lifetime_01.json').write_text(json.dumps(configs, indent=2) + '\n')
template = json.loads(Path('/gxl-workspace/humming_stage_20261205/results/final_clean_1.json').read_text())
(work / 'harness/compile_contract.json').write_text(json.dumps({k: template[k] for k in ['layer', 'compute', 'fixture_sha256']}, indent=2) + '\n')
print('Prepared', work, 'with', len(configs), 'compile-only candidates')
