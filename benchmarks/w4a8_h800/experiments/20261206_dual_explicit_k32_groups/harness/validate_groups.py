import json
import os
import subprocess
import sys
import time
from pathlib import Path

work = Path('/gxl-workspace/humming_dual_audit_20261206')
uuid = 'GPU-0d751894-d656-ec9a-8dbd-6c27da830c5a'
env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0'}
candidate = json.loads((work / 'harness/groups_compile.json').read_text())[0]
original = json.loads(Path('/gxl-workspace/humming_stage_20261205/harness/original_final.json').read_text())[0]
(work / 'harness/groups_correctness.json').write_text(json.dumps([original, candidate], indent=2) + '\n')
boundary = '/gxl-workspace/humming_fixedtile_20261205/harness/fixture_boundaries.json'
shutil_source = Path(boundary)
(work / 'harness/groups_fixture_boundaries.json').write_bytes(shutil_source.read_bytes())
statuses = []


def call(tag, command):
    output = work / 'results' / (tag + '.log')
    assert not output.exists()
    for attempt in range(60):
        processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
        if uuid not in processes:
            break
        time.sleep(2)
    else:
        raise RuntimeError('Designated GPU is not idle')
    with output.open('w') as f:
        result = subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT)
    statuses.append(dict(tag=tag, command=command, returncode=result.returncode))
    (work / 'results/groups_validation_status.json').write_text(json.dumps(statuses, indent=2) + '\n')
    print(tag, result.returncode, flush=True)
    if result.returncode:
        raise RuntimeError('Validation failed: ' + str(output))


bench = [sys.executable, '-u', str(work / 'harness/bench_stage.py')]
for tag, seed, fixture in [('seed_20261204', 20261204, None), ('seed_20261205', 20261205, None), ('boundary', 20261205, boundary)]:
    command = bench + ['--configs', str(work / 'harness/groups_correctness.json'), '--seed', str(seed),
                       '--require-bitwise', '--smoke', '--output', str(work / 'results' / ('groups_check_' + tag + '.json'))]
    if fixture:
        command += ['--fixture', fixture]
    call('groups_check_' + tag, command)
for tool in ['memcheck', 'synccheck']:
    command = ['/usr/local/cuda-12.9/bin/compute-sanitizer', '--tool', tool, '--error-exitcode', '99', '--kernel-name', 'kns=humming']
    if tool == 'synccheck':
        command += ['--num-cuda-barriers', '1024']
    command += bench + ['--configs', str(work / 'harness/groups_correctness.json'), '--require-bitwise', '--smoke',
                       '--fixture', boundary, '--output', str(work / 'results' / ('groups_check_' + tool + '.json'))]
    call('groups_check_' + tool, command)
