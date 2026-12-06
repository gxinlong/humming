"""Strengthen only the wait threshold of an isolated compiled control."""
import hashlib
import json
import struct
import subprocess
from pathlib import Path

work = Path('/gxl-workspace/humming_dual_audit_20261206')
nvdisasm = '/usr/local/cuda-12.9/bin/nvdisasm'


def text_section(data):
    assert data[:6] == b'\x7fELF\x02\x01'
    shoff = struct.unpack_from('<Q', data, 40)[0]
    size, count, names_id = struct.unpack_from('<HHH', data, 58)
    sections = [struct.unpack_from('<IIQQQQIIQQ', data, shoff + i * size) for i in range(count)]
    names = sections[names_id]
    strings = data[names[4]:names[4] + names[5]]
    matches = [s for s in sections if bytes(strings[s[0]:]).split(b'\0')[0].startswith(b'.text.')]
    assert len(matches) == 1
    return matches[0][4:6]


def disassemble(path):
    return json.loads(subprocess.check_output([nvdisasm, '-json', str(path)], text=True))[1][0]['sass-instructions']


def patch_cubin(source, mode):
    assert mode == 'groups_wait1'
    source = Path(source)
    original = source.read_bytes()
    data = bytearray(original)
    start, size = text_section(data)
    old = disassemble(source)
    assert len(old) * 16 == size
    # Take the encoded immediate from an independently disassembled wait1.
    reference = Path('/gxl-workspace/humming_overlap_followup_20261206/artifacts/dual64_slab_r10_s4.cubin')
    reference_data = reference.read_bytes()
    reference_start, _ = text_section(reference_data)
    reference_sass = disassemble(reference)
    ref_index = next(i for i,x in enumerate(reference_sass) if x.get('opcode') == 'WARPGROUP.DEPBAR.LE' and x['operands'] == 'gsb0,0x1')
    ref_lo, ref_hi = struct.unpack_from('<QQ', reference_data, reference_start + ref_index * 16)
    operand_mask = (1 << 41) - 1
    offsets = []
    for i, inst in enumerate(old):
        if inst.get('opcode') == 'WARPGROUP.DEPBAR.LE' and inst['operands'] == 'gsb0,0x4':
            lo, hi = struct.unpack_from('<QQ', data, start + i * 16)
            assert lo == ref_lo
            struct.pack_into('<QQ', data, start + i * 16, lo, (hi & ~operand_mask) | (ref_hi & operand_mask))
            offsets.append(i * 16)
    assert len(offsets) == 31
    dst = work / 'artifacts/groups_wait1_control.cubin'
    dst.write_bytes(data)
    new = disassemble(dst)
    assert len(old) == len(new)
    for a,b in zip(old,new):
        expected = dict(a)
        if a.get('opcode') == 'WARPGROUP.DEPBAR.LE' and a['operands'] == 'gsb0,0x4':
            expected['operands'] = 'gsb0,0x1'
        assert b == expected, (a,b)
    manifest = dict(source=str(source), source_sha256=hashlib.sha256(original).hexdigest(),
                    output=str(dst), output_sha256=hashlib.sha256(data).hexdigest(),
                    changed_offsets=offsets, changed_bytes=sum(a!=b for a,b in zip(original,data)),
                    description='Strengthen wait4 to wait1 only; retain all register allocations and instruction scheduling.')
    (work / 'analysis/groups_wait1_control.json').write_text(json.dumps(manifest, indent=2))
    return str(dst)
