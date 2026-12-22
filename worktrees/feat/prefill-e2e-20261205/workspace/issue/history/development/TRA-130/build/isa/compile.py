import os, shlex, subprocess, re
from pathlib import Path
build=Path(os.environ['OUT_DIR'])/'build'
isa=build/'isa'
unit=build/'setup-src/csrc/mqa_logits/fp8_fp4'
opts=dict(line.split(' = ',1) for line in (build/'objects/build.ninja').read_text().splitlines() if ' = ' in line)
for label,source in [('base',isa/'base.cu'),('candidate',unit/'fp8_fp4_mqa_logits.cu')]:
    flags = [f for f in shlex.split(opts['cuda_cflags'])+shlex.split(opts['cuda_post_cflags']) if f!='-c']
    target = isa/(label+'.s')
    subprocess.run([opts['nvcc'],*flags,'-I'+str(unit),'-S','--cuda-device-only','-x','hip',str(source),'-o',str(target)],check=True)
    asm=target.read_text()
    lines=asm.splitlines()
    for i,line in enumerate(lines):
        if 'persistent128_q16_kernel' not in line or not line.startswith('_Z') or ':' not in line:continue
        tail=next((j for j in range(i+1,len(lines)) if '; Occupancy:' in lines[j]),None)
        if tail is None:continue
        body=lines[i:tail+1]
        print(label,line[:85],lines[tail].strip(),'static_s_barrier',sum(bool(re.match(r'\s*s_barrier\b',l)) for l in body),flush=True)
