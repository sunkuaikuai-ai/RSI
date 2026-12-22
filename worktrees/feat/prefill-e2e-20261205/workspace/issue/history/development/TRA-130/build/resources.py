"""Read AMDGPU msgpack code-object metadata without opening a GPU."""
import glob,mmap,msgpack,os,re
from pathlib import Path
def inspect(path):
    seen=set()
    with open(path, 'rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
        label=b'amdhsa.kernels'
        pos=0
        while (hit:=data.find(label,pos))>=0:
            pos=hit+len(label)
            if data[hit-2] not in range(0x81,0x91):continue
            unpack=msgpack.Unpacker(raw=False,strict_map_key=False)
            unpack.feed(data[hit-2:hit+2**20])
            try:note=next(unpack)
            except (StopIteration,ValueError,UnicodeDecodeError):continue
            if 'gfx936' not in str(note.get('amdhsa.target','')):continue
            for k in note['amdhsa.kernels']:
                name=k['.name']
                if not any(s in name for s in ('persistent128_q16','dequantize_selected_wave','dsv4_mark_bitmap_gfx936')):continue
                if name in seen:continue
                seen.add(name)
                print(Path(path).name,name,*[k.get(key) for key in ('.vgpr_count','.sgpr_count','.group_segment_fixed_size','.private_segment_fixed_size','.vgpr_spill_count')],flush=True)
    if not seen:raise RuntimeError(f'no matching gfx936 code objects in {path}')
print('object kernel vgpr sgpr LDS_bytes private_bytes vgpr_spill_count')
inspect(glob.glob('/usr/local/lib/python3.12/site-packages/lightop/op.*.so')[0])
inspect(glob.glob(os.environ['OUT_DIR']+'/build/tra130_native*.so')[0])
