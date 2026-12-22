from pathlib import Path

def candidate(s):
    s=s.replace('        auto store_half =', '''        Element owned[Chunks][16];
        auto store_half =''')
    s=s.replace('                if constexpr (Groups == 1) {\n                    #pragma unroll\n                    for (int t = 0; t < 16; ++t) tSrK(t,0,0) = frag[t];', '''                if constexpr (Groups == 2) {
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) owned[j][t] = frag[t];
                }
                if constexpr (Groups == 1) {
                    #pragma unroll
                    for (int t = 0; t < 16; ++t) tSrK(t,0,0) = frag[t];''')
    needle='for (int t = 0; t < 16; ++t) tSrK(t,0,0) = src(t&7,0,2*k+(t>>3));'
    assert needle in s
    return s.replace(needle,'''for (int t = 0; t < 16; ++t)
                    tSrK(t,0,0) = grp_idx == k / Chunks ? owned[k % Chunks][t]
                                                         : src(t&7,0,2*k+(t>>3));''')

if __name__=='__main__':
    from shutil import copytree
    b=Path('build_flashmla')
    d=b/'A14'
    d.mkdir(exist_ok=True)
    copytree(b/'hip_src/csrc/gfx93/decode/sparse_fp8', d/'src', dirs_exist_ok=True)
    p=d/'src/sq6_shared_hip.cuh'
    p.write_text(candidate(p.read_text()))
    original=Path('../../TRA-134/build.sh').read_text()
    conf=original[original.index('CXX11_ABI='):original.index('# --------')]
    flags=original[original.index('FM_PROJ_INCS='):original.index('LO_PROJ_INCS=')]
    cc=next(line.strip().rstrip(' &') for line in original.splitlines() if line.strip().startswith('aicc ') and 'model1_persistent_h64.hip' in line)
    cc=cc.replace('${FM_HIP}/csrc/gfx93/decode/sparse_fp8/instantiations','${TRIAL}/src/instantiations').replace('${BUILD_FM}/model1','${TRIAL}/model1')
    ld=original[original.index('  g++ -shared "${BUILD_FM}'):original.index('  mv -f "${FM_SO}')]
    ld=ld.replace('${BUILD_FM}/model1','${TRIAL}/model1').replace('${FM_SO}.new','${TRIAL}/_tra134_flashmla${EXT_SUFFIX}')
    (d/'compile.sh').write_text('set -eu\nBUILD_FM="$PWD/build_flashmla"\nTRIAL="$BUILD_FM/A14"\nFM_HIP="$BUILD_FM/hip_src"\n'+conf+flags+cc+'\n'+ld)
