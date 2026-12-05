"""Compile candidate kernels and inspect SASS before executing any GEMM."""
import collections
import hashlib
import json
import subprocess
import traceback
from pathlib import Path

import torch
from humming.jit.compiler import Compiler, NVRTCCompiler
from humming.jit.runtime import KernelRuntime
from humming.kernel.humming import HummingKernel

work = Path('/gxl-workspace/humming_lifetime_20261206')
contract = json.loads((work / 'harness/compile_contract.json').read_text())
configs = json.loads((work / 'harness/lifetime_01.json').read_text())
native_flags = NVRTCCompiler.get_flags
records = []
for cfg in configs:
    record = dict(cfg)
    try:
        Compiler.humming_include_dir = staticmethod(lambda: cfg['include_root'])
        NVRTCCompiler.get_flags = classmethod(lambda cls, *args, **kwargs: [
            '--ptxas-options=--register-usage-level=' + str(cfg.get('register_usage_level', 10))
            if flag.startswith('--ptxas-options=--register-usage-level=') else flag
            for flag in native_flags(*args, **kwargs)])
        KernelRuntime._instances.clear()
        HummingKernel._str2kernel_cache.clear()
        prepared = HummingKernel.prepare_kernels(contract['layer'], contract['compute'], cfg['tune'], device=0)
        kernel = HummingKernel._id2kernel[int(prepared[2])]
        cubin = Path(kernel.kernel_filename)
        output = work / 'artifacts' / (cfg['name'] + '.cubin')
        output.write_bytes(cubin.read_bytes())
        record.update(cubin=str(output), cubin_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                      threads=kernel.num_threads, producer_registers=kernel.producer_registers,
                      consumer_registers=kernel.consumer_registers)
        disasm = json.loads(subprocess.check_output(['/usr/local/cuda-12.9/bin/nvdisasm', '-json', str(output)], text=True))
        instructions = disasm[1][0]['sass-instructions']
        (work / 'analysis' / (cfg['name'] + '_sass.json')).write_text(json.dumps(instructions, indent=2) + '\n')
        sass = subprocess.check_output(['/usr/local/cuda-12.9/bin/cuobjdump', '-sass', str(output)], text=True)
        (work / 'analysis' / (cfg['name'] + '.sass')).write_text(sass)
        counts = collections.Counter(x.get('opcode') for x in instructions)
        record['opcode_counts'] = dict(counts)
        record['resources'] = subprocess.check_output(['/usr/local/cuda-12.9/bin/cuobjdump', '-res-usage', str(output)], text=True).strip().splitlines()[-1]
        record['depbar_instructions'] = [x for x in instructions if x.get('opcode', '').startswith('WARPGROUP.DEPBAR')]
        print(cfg['name'], record['resources'], 'QGMMA', sum(v for k, v in counts.items() if k.startswith('QGMMA')),
              'WARPGROUP.DEPBAR', sum(v for k, v in counts.items() if k.startswith('WARPGROUP.DEPBAR')), flush=True)
    except Exception as exc:
        record['error'] = str(exc)
        traceback.print_exc()
    records.append(record)
    (work / 'results/lifetime_01_compile_verified.json').write_text(json.dumps({'contract': contract, 'candidates': records}, indent=2) + '\n')
print('Compile/SASS inspection complete; no GEMM was executed.', flush=True)
