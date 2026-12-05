import json
import shutil
import statistics
from pathlib import Path

work = Path('/gxl-workspace/humming_overlap_followup_20261206')
status = json.loads((work / 'results/depth_validation_status.json').read_text())
assert len(status) == 7 and all(x['returncode'] == 0 for x in status)
for tool in ['memcheck', 'synccheck']:
    log = (work / 'results' / ('depth_check_' + tool + '.log')).read_text()
    assert 'ERROR SUMMARY: 0 errors' in log, tool
for name in ['profile.py', 'validate_depth.py']:
    shutil.copy2(Path('/gxl-workspace/humming_followup_tools_20261206') / name, work / 'harness' / name)

text = '''# Pipeline depth: retain eight stages on the original tile

Date: 2026-12-06. Status: retain as an explicit workload-specific tuning configuration after independent validation. CTA remains 96x128x128, warp shape 96x16x128, one CTA/SM, one kernel and one stream; use_tma_c=false remains selected. The only additional retained change is num_stages=4 -> 8. Production headers are unchanged.

## Capacity and sweep

Compile 19 configurations and time the 16 that fit shared memory without spills. All timed outputs match original Humming bitwise over 83,886,080 elements. The 96-wide ring fits through nine stages (223232 dynamic shared bytes); stage 10 requests 244736 and exceeds the opt-in limit. The 64-wide ring fits through 12 stages (230400 dynamic bytes); stage 13 requests 247808 and is excluded. All candidate cubins report 168 launch registers and no stack/local spill; compilation alone does not validate launch shared-memory capacity.

Five alternating paired blocks, in milliseconds:

| Configuration | Mean ms |
|---|---:|
'''
sweep = json.loads((work / 'results/depth_paired.json').read_text())
for row in sweep['candidates']:
    assert row['check']['fraction_identical'] == 1 and 'error' not in row
    text += f"| {row['name']} | {statistics.mean(row['paired_times_us']) / 1000:.6f} |\n"
text += '''
The ordinary 96-wide eight-stage configuration wins this sweep. Combining early release with eight/nine stages regresses. Neither deeper 64-wide single partial nor dual partial beats the original-tile control. Increasing capacity is therefore not a monotonic speedup.

## Independent confirmation

| Batch | Blocks | Four-stage control ms | Eight-stage candidate ms | Time reduction |
|---|---:|---:|---:|---:|
'''
confirmations = []
for filename in ['depth_paired.json', 'depth_final_paired.json', 'depth_confirmation.json']:
    data = json.loads((work / 'results' / filename).read_text())
    rows = {r['name']: r for r in data['candidates']}
    a = rows['control96']['paired_times_us']
    b = rows['single96_s8']['paired_times_us']
    ratio = (1 - statistics.mean(b) / statistics.mean(a)) * 100
    text += f'| {filename} | {len(a)} | {statistics.mean(a)/1000:.6f} | {statistics.mean(b)/1000:.6f} | {ratio:.2f}% |\n'
    confirmations.append(dict(file=filename, blocks=len(a), control_us=statistics.mean(a), candidate_us=statistics.mean(b), reduction_pct=ratio))
(work / 'analysis/depth_confirmations.json').write_text(json.dumps(confirmations, indent=2) + '\n')
text += '''
This is a modest workload-specific gain with visible block variability, not a universal speedup. Each invocation uses the same paired input tensors, 10 warmups and 100 complete CUDA Graph replays per timing block, with only the final synchronization. Profiling is separate. The earlier 1.415 ms historical result is not used as a substitute for these fresh controls.

## NCU and interpretation

| Configuration | Tensor % | DRAM % | Issue-active | Eligible | Warp instructions M | DRAM GB | Shared bytes/block |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
profiles = json.loads((work / 'results/depth_ncu.json').read_text())
for row in profiles:
    m = row['metrics']
    vals = [row['name'],
            f"{m['sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed']:.3f}",
            f"{m['dram__cycles_active.avg.pct_of_peak_sustained_elapsed']:.3f}",
            f"{m['smsp__issue_active.avg.per_cycle_active']:.5f}",
            f"{m['smsp__warps_eligible.avg.per_cycle_active']:.5f}",
            f"{m['smsp__inst_executed.sum']/1e6:.3f}",
            f"{(m['dram__bytes_read.sum']+m['dram__bytes_write.sum'])/1e9:.4f}",
            str(int(m['launch__shared_mem_per_block']))]
    text += '| ' + ' | '.join(vals) + ' |\n'
text += '''
Tensor and DRAM metrics are `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed` and `dram__cycles_active.avg.pct_of_peak_sustained_elapsed`. All dynamic local load/store counts are zero. Larger staging provides more buffering/in-flight capacity, and measured issue efficiency improves slightly. No new producer timestamp probe was run, so this does not quantify exactly how much free-slot waiting was removed. DRAM bytes rise about 2% in these captures; the DRAM utilization increase includes both that traffic change and reduced profiler duration. Neither metric reaches 80%, and unprofiled latency remains above 0.8 ms.

## Correctness and delivery

- Original captured-routing fixture: full bitwise output equality in all three paired batches.
- Additional seeds 20261204 and 20261205: full bitwise comparison to freshly executed original Humming.
- 512-expert empty/boundary routing through size 257: full bitwise equality. The fixture is archived under harness/.
- Memcheck and synccheck: ERROR SUMMARY: 0 errors; synccheck uses --num-cuda-barriers 1024 as in the original validated setup.
- Independent sampled FP32 checks pass; these do not replace the full original-Humming comparison.

Update the explicit recommended tuning to eight stages after this evidence is committed. Preserve a four-stage control configuration. No library-wide heuristic/default change or remote push is implied. The larger shared allocation (202752 vs 116736 bytes/block) is the main resource tradeoff; occupancy remains one CTA/SM for this target.
'''
(work / 'docs/depth.md').write_text(text)
print('Depth report ready; validation and three paired batches verified.')
