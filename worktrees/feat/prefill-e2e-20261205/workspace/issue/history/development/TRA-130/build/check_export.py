import os, shlex, subprocess
from pathlib import Path
build = Path(os.environ['OUT_DIR'])/'build'
opts = {}
for line in (build/'objects/build.ninja').read_text().splitlines():
    if ' = ' in line:
        name,val=line.split(' = ',1)
        opts[name]=shlex.split(val)
for target,flag in [('op', []),('_dsv4_topk_workspace',['-DLIGHTOP_TOPK_WORKSPACE_ONLY'])]:
    post=[f'-DTORCH_EXTENSION_NAME={target}' if x.startswith('-DTORCH_EXTENSION_NAME=') else x for x in opts['post_cflags']]
    out=build/(target+'_export.o')
    subprocess.run([*opts['cxx'],*opts['cflags'],*flag,*post,str(build/'setup-src/csrc/pybind/export_hip.cpp'),'-o',str(out)],check=True)
    print('PASS',target,out.stat().st_size,flush=True)
