from pathlib import Path
import struct,subprocess
root=Path(__file__).resolve().parent
for p in sorted((*root.glob('*_kv/*.cuda.o'),*root.parent.glob('torch_ext/*/*/*.cuda.o'))):
 data=p.read_bytes()
 magic=b'__CLANG_OFFLOAD_BUNDLE__'
 i=data.index(magic)
 n,=struct.unpack_from('<Q',data,i+len(magic))
 j=i+len(magic)+8
 for _ in range(n):
  offset,size,l=struct.unpack_from('<QQQ',data,j)
  arch=data[j+24:j+24+l]
  j+=24+l
  if b'gfx938' in arch:
   f=root/(p.parent.name+'.hsaco')
   f.write_bytes(data[i+offset:i+offset+size])
   notes=subprocess.check_output(['/opt/dtk/llvm/bin/llvm-readobj','--notes',f],text=True)
   print(p)
   print('\n'.join(line.strip() for line in notes.splitlines() if any(key in line for key in ('.name:', '.group_segment_fixed_size:', '.private_segment_fixed_size:', '.vgpr_count:', '.sgpr_count:', '.wavefront_size:')) and not ('.name:' in line and 'kernel' not in line.lower())))
