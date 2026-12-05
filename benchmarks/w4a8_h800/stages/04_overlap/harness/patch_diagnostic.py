"""SM90 diagnostic controls. Never modifies the original CUBIN or instructions' arithmetic."""
import json,re,struct,subprocess,hashlib
from pathlib import Path
NV='/usr/local/cuda-12.9/bin/nvdisasm'
def patch_cubin(source,mode):
 source=Path(source);data=bytearray(source.read_bytes());assert data[:6]==b'\x7fELF\x02\x01'
 shoff=struct.unpack_from('<Q',data,40)[0];shentsize,shnum,shstr=struct.unpack_from('<HHH',data,58)
 sections=[struct.unpack_from('<IIQQQQIIQQ',data,shoff+i*shentsize) for i in range(shnum)]
 names=sections[shstr];strings=data[names[4]:names[4]+names[5]]
 text=[s for s in sections if bytes(strings[s[0]:]).split(b'\0')[0].startswith(b'.text.')]
 assert len(text)==1
 section=text[0];start,size=section[4:6];dis=json.loads(subprocess.check_output([NV,'-json',str(source)],text=True));fun=dis[1][0];insts=fun['sass-instructions'];assert len(insts)*16==size
 original=bytes(data);changes=[]
 if mode in ('reuse_all','reuse_none','reuse_runs'):
  for i,x in enumerate(insts):
   if x.get('opcode')!='FFMA':continue
   ops=x['operands'].split(',');assert len(ops)==4 and all(re.fullmatch(r'R(?:\d+|Z)(?:\.reuse)?',o) for o in ops)
   location=start+i*16+8;word=struct.unpack_from('<Q',data,location)[0];old=word
   # nvdisasm on this SM90 CUBIN confirms bit 59 is source-1 (second source) reuse.
   assert bool(word&(1<<59))==('.reuse' in ops[2])
   if mode=='reuse_all':word|=1<<59
   elif mode=='reuse_none':word&=~(1<<59)
   else:
    nxt=insts[i+1] if i+1<len(insts) else {}
    keep=nxt.get('opcode')=='FFMA' and nxt['operands'].split(',')[2].replace('.reuse','')==ops[2].replace('.reuse','')
    word=(word|(1<<59)) if keep else (word&~(1<<59))
   if word!=old:struct.pack_into('<Q',data,location,word);changes.append(i*16)
 elif mode in ('ffma_swap','ffma_swap_reuse'):
  for i,x in enumerate(insts):
   if x.get('opcode')!='FFMA':continue
   ops=x['operands'].split(',');assert len(ops)==4
   assert all(re.fullmatch(r'R(?:\d+|Z)(?:\.reuse)?',o) for o in ops)
   location=start+i*16;lo,hi=struct.unpack_from('<QQ',data,location)
   reg=lambda s:255 if s.replace('.reuse','')=='RZ' else int(s.replace('.reuse','')[1:])
   assert ((lo>>24)&255)==reg(ops[1]) and ((lo>>32)&255)==reg(ops[2])
   assert bool(hi&(1<<58))==('.reuse' in ops[1])
   assert bool(hi&(1<<59))==('.reuse' in ops[2])
   lo=(lo&~((255<<24)|(255<<32)))|(reg(ops[2])<<24)|(reg(ops[1])<<32)
   b0,b1=(hi>>58)&1,(hi>>59)&1
   hi=(hi&~(3<<58))|(b1<<58)|(b0<<59)
   if mode=='ffma_swap_reuse':hi|=1<<58
   struct.pack_into('<QQ',data,location,lo,hi);changes.append(i*16)
 elif mode=='wait0':
  refs=[i for i,x in enumerate(insts) if x.get('opcode')=='WARPGROUP.DEPBAR.LE' and x.get('operands')=='gsb0,0x0'];assert len(refs)==1
  lo0,hi0=struct.unpack_from('<QQ',data,start+refs[0]*16);operand_mask=(1<<41)-1
  for i,x in enumerate(insts):
   if x.get('opcode')=='WARPGROUP.DEPBAR.LE' and x.get('operands')=='gsb0,0x1':
    lo,hi=struct.unpack_from('<QQ',data,start+i*16);struct.pack_into('<QQ',data,start+i*16,lo0,(hi&~operand_mask)|(hi0&operand_mask));changes.append(i*16)
  assert len(changes)==31
 else:raise ValueError(mode)
 assert changes
 dest=source.with_name('diagnostic_'+mode+'.cubin');dest.write_bytes(data)
 # Ensure the disassembler sees only the requested instruction-field change.
 new=json.loads(subprocess.check_output([NV,'-json',str(dest)],text=True))[1][0]['sass-instructions'];assert len(new)==len(insts)
 for i,(a,b) in enumerate(zip(insts,new)):
  if mode=='wait0':
   expected=dict(a)
   if a.get('opcode')=='WARPGROUP.DEPBAR.LE' and a.get('operands')=='gsb0,0x1':expected['operands']='gsb0,0x0'
   assert b==expected,(i,a,b)
  elif mode.startswith('ffma_swap'):
   expected=dict(a)
   if a.get('opcode')=='FFMA':
    ops=a['operands'].split(',');ops[1],ops[2]=ops[2],ops[1]
    if mode=='ffma_swap_reuse':ops[1]=ops[1].replace('.reuse','')+'.reuse'
    expected['operands']=','.join(ops)
   assert b==expected,(i,a,b,expected)
  else:
   aa=json.dumps(a).replace('.reuse','');bb=json.dumps(b).replace('.reuse','');assert aa==bb,(i,a,b)
 dest.with_suffix('.json').write_text(json.dumps({'source':str(source),'source_sha256':hashlib.sha256(original).hexdigest(),'result_sha256':hashlib.sha256(data).hexdigest(),'mode':mode,'changed_offsets':changes},indent=2))
 return str(dest)
