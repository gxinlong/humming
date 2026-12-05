import argparse
import collections
import hashlib
import json
import subprocess
import traceback
from pathlib import Path

from humming.jit.compiler import Compiler, NVRTCCompiler
from humming.jit.runtime import KernelRuntime
from humming.kernel.humming import HummingKernel

work = Path('/gxl-workspace/humming_overlap_followup_20261206')
p = argparse.ArgumentParser()
p.add_argument('--configs', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
assert not args.output.exists()
contract = json.loads((work / 'harness/contract.json').read_text())
native_flags = NVRTCCompiler.get_flags
rows = []
for cfg in json.loads(args.configs.read_text()):
    row = dict(cfg)
    try:
        Compiler.humming_include_dir = staticmethod(lambda: cfg['include_root'])
        NVRTCCompiler.get_flags = classmethod(lambda cls, *a, **kw: [
            '--ptxas-options=--register-usage-level=' + str(cfg.get('register_usage_level', 10))
            if flag.startswith('--ptxas-options=--register-usage-level=') else flag
            for flag in native_flags(*a, **kw)])
        KernelRuntime._instances.clear()
        HummingKernel._str2kernel_cache.clear()
        prepared = HummingKernel.prepare_kernels(contract['layer'], contract['compute'], cfg['tune'], device=0)
        kernel = HummingKernel._id2kernel[int(prepared[2])]
        cubin = Path(kernel.kernel_filename)
        output = work / 'artifacts' / (cfg['name'] + '.cubin')
        output.write_bytes(cubin.read_bytes())
        row.update(cubin=str(output), cubin_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                   threads=kernel.num_threads, producer_registers=kernel.producer_registers,
                   consumer_registers=kernel.consumer_registers, shared_memory=kernel.estimated_smem_size)
        disasm = json.loads(subprocess.check_output(['/usr/local/cuda-12.9/bin/nvdisasm', '-json', str(output)], text=True))[1][0]['sass-instructions']
        (work / 'analysis' / (cfg['name'] + '_sass.json')).write_text(json.dumps(disasm, indent=2) + '\n')
        sass = subprocess.check_output(['/usr/local/cuda-12.9/bin/cuobjdump', '-sass', str(output)], text=True)
        (work / 'analysis' / (cfg['name'] + '.sass')).write_text(sass)
        counts = collections.Counter(x.get('opcode') for x in disasm)
        row['opcode_counts'] = dict(counts)
        row['resources'] = subprocess.check_output(['/usr/local/cuda-12.9/bin/cuobjdump', '-res-usage', str(output)], text=True).strip().splitlines()[-1]
        row['waits'] = [x for x in disasm if x.get('opcode', '').startswith('WARPGROUP.DEPBAR')]
        print(cfg['name'], row['resources'], 'smem', row['shared_memory'],
              'QGMMA', sum(v for k, v in counts.items() if k.startswith('QGMMA')),
              'WGDEPBAR', len(row['waits']), flush=True)
    except Exception as exc:
        row['error'] = str(exc)
        traceback.print_exc()
    rows.append(row)
    args.output.write_text(json.dumps({'contract': contract, 'candidates': rows}, indent=2) + '\n')
