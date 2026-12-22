from pathlib import Path
import csv, json, re, subprocess, hashlib
d=Path('../../TRA-134')
out=Path('ext_cache/resume_evidence_dir').read_text().strip()
rd=Path(out).relative_to(d.resolve()).as_posix()
traced={}
for variant,log in [('base','base_hip_alloc.log'),('opt','hip_alloc.log')]:
    text=(d/rd/log).read_text()
    assert "positive control {'hipMalloc': 2}" in text
    got=set(re.findall(r'HIP allocation API callbacks track=(A|B) bs=(\d+) phase=(capture|replay) count=0',text))
    assert got=={(t,str(n),phase) for t in 'AB' for n in (2,3,4,5,8) for phase in ('capture','replay')}
    traced[variant]=len(got)

def rows(file):
    return [json.loads(l) for l in (d/file).read_text().splitlines() if l.startswith('{')]
def times(file):
    data={(j['bs'],j['track']):j for j in rows(file) if 'median_ms' in j}
    assert len(data)==10,file
    return data
def table(base,opt):
    out=['| M | A 基线 | A 优化 | B 基线 | B 优化 | 合计基线 | 合计优化 | 节省 ms | 降幅 |','|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for bs in (2,3,4,5,8):
        a,c,b,e=(m[bs,t]['median_ms'] for t in 'AB' for m in (base,opt))
        ref=a+b;res=c+e
        out.append(f'| {bs*6} | {a:.4f} | {c:.4f} | {b:.4f} | {e:.4f} | {ref:.4f} | {res:.4f} | {ref-res:.4f} | {(ref-res)/ref:.1%} |')
    return '\n'.join(out)
base=times('base_cold_full.log');opt=times('release_cold.log')
regular=times('base.log');candidate=times(rd+'/release_perf.log')
for ds in (base,opt):
    for j in ds.values():
        assert j['evict_bytes']>=4*j['reported_L2_bytes']>0 and len(j['samples_ms'])==9
        assert j['capture']['num_device_alloc']==0 and j['capture']['segment.all.allocated']==0
        assert not any(j['replay'].values())
for j in candidate.values(): assert not any(j['replay_alloc'].values())
ar=(d/rd/'l1_a.log').read_text()
br=(d/'L1_index_release.log').read_text()
assert ar.count('out/lse max ULP [0, 0]')==40
assert br.count('token mismatches 0; switches off bit-exact')==10 and br.count('cutoff ties PASS')==5
bmax=max(map(int,re.findall(r'max logits ULP (\d+)',br)))
base_names=rows('base_graph.log');opt_names=rows('release_graph.log')
nk={r['track']:list(r['eager_kernels']) for r in opt_names if 'eager_kernels' in r}
assert any('flash_sq6_shared_kv' in n for n in nk['A'])
for need in ('_stage_fp4_word_pages','fp4_paged_logits_metadata','fp4_paged_logits_req6_gfx938','fast_topk512_proposal_kernel','fast_topk512_compact_kernel','fast_topk512_finalize_kernel','_topk_native_output'):
    assert any(need in n for n in nk['B']),need
assert not any('_topk_live_scores' in n for n in nk['B'])
l0=(d/'l0_final_opt.log').read_text()
assert l0==(d/'l0_final_base.log').read_text() and '1 fail' in l0
sh=rows('shared_release.log')
assert len(sh)==20
byshared={(j['bs'],j['layout'],j['flag']):j['median_ms'] for j in sh}
res=list(csv.DictReader((d/'resources.csv').open()))
def kernel(variant,pattern):
    return next(x for x in res if x['variant']==variant and re.search(pattern,x['symbol']))
rtable=['| 编译路径 | SGPR | VGPR | SGPR spill | VGPR spill | scratch B/lane |','|---|---:|---:|---:|---:|---:|']
for label,v,expr in [
    ('A 基线 fixed / 有长度','base','flash_fwd_fixed.*Lb1E'),
    ('A 优化单组 / 显式 Sq6','opt','flash_sq6.*Lb0ELi1'),
    ('A 优化双组 / 显式 Sq6','opt','flash_sq6.*Lb0ELi2'),
    ('B 基线六行 persistent','base','req6_gfx938ILb1E'),
    ('B 优化六行 / 动态划分','opt','req6_gfx938ILb1ELb1ELb1'),
]+[(f'Top512 {n} {v}',v,rf'512_{n}_kernelILb0'+('ELb1' if v=='opt' else 'E')) for n in ('proposal','compact','finalize') for v in ('base','opt')]:
    r=kernel(v,expr);rtable.append('| '+' | '.join([label]+[r[k] for k in ['SGPRs','VGPRs','SGPRs Spill','VGPRs Spill','ScratchSize [bytes/lane]']])+' |')
notes=[]
for repo in ('flashmla','lightop','adapter-das'):
    git=lambda *args:subprocess.check_output(['git','-C',repo,*args],text=True).strip()
    patch=d/(repo+'_inc.patch')
    check=(d/'apply_check.log').read_text()
    sig=hashlib.sha256(patch.read_bytes()).hexdigest()
    assert sig in check and repo+' '+git('rev-parse','phase2-base')+' git apply --check (base files) and --check --cached PASS' in check
    notes.append(f"- **{repo}** 基线 `{git('rev-parse','phase2-base')}`，改动 "+'、'.join('`'+f+'`' for f in git('diff','--name-only','phase2-base').splitlines())+f'。[{repo}_inc.patch]({repo}_inc.patch)')
tests=[(d/rd/f).read_text() for f in ['gpu_units.log','cpu_units.log','flash_units.log']]
assert re.search('297 passed, 4 skipped',tests[0]) and '27 passed' in tests[1] and tests[2].count('FlashMLA reference PASS')==5
gain=sum(base[4,t]['median_ms']-opt[4,t]['median_ms'] for t in 'AB')
audited=times(rd+'/rebuild_cold.log')
audit_log=(d/rd/'patch_code_comparison.log').read_text()
assert audit_log.count('whole .text identical flash_mla')==3
assert audit_log.count('whole .text identical lightop')==1 and audit_log.count('FP4 identical ')==6
assert 'different instruction bytes:\n18\n' in audit_log
assert '280 passed, 4 skipped' in (d/rd/'rebuild_fp4_units.log').read_text()
assert (d/rd/'rebuild_l1_b.log').read_text().count('max logits ULP 0 token mismatches 0')==10
assert (d/rd/'manifest.log').read_text().count('PASS final capture')==2
s=f'''# TRA-134 Phase 2 单卡离线验收

在 nmz30 的 `vllm_033_1126_laibao` 容器、gfx938 HCU[0]（64 CU）上，M=24 显式清 L2 后，FlashMLA 40 层与 Indexer 8 层合计节省 **{gain:.4f} ms**。L1、非默认流 Graph 和三仓补丁校验通过。累计 2.0–2.5 ms 目标未达到，距 2.0 ms 尚差 {2-gain:.4f} ms。A 的 40L 耗时距 1.7 ms 上限还差 {opt[4,"A"]["median_ms"]-1.7:.4f} ms，B 的 8L 耗时距 1.2 ms 上限还差 {opt[4,"B"]["median_ms"]-1.2:.4f} ms。合计为两组独立链路中位数之和。38.43 ms 服务时间未在本次离线验收中复测。

按用户记录，17:45 上轮依要求停止，退出码 143。当时显式 Cold-L2 与核名日志已完整，HIP 分配追踪日志为空，普通循环计时还未出样本。三份 17:44 补丁保持原字节。恢复后的计时、分配追踪和最终单测写入新目录，保留原日志及旧版总结。[停止记录]({rd}/resume.log) · [上轮总结快照]({rd}/SUMMARY.before.md) · [补丁与二进制核对]({rd}/manifest.log)

## 同口径性能

单位为 ms。每个并发先设相同随机种子。A 使用 40 层独立的两个 64 槽页池，BF16 Q 为 `[bs,6,64,512]`，MODEL1 的每槽 584 B，主、辅各选 128 和 512 个槽。同请求六行约 90% 成员共享，各行独立打乱顺序。B 走 8 次 metadata / FP4 logits / 有序 Top-512，H=32、容量 131072，六行长度从 131067 递增至 131072。前 3 层为 32-record 随机物理页表，后 5 层为原生 64-record 页。两边使用相同输入与图构造脚本。计时脚本为 B 预分配 logits 输出，并计入实际的 staging、metadata、score 与 Top-512 kernel。

**显式 Cold-L2 单次 replay**。设备报告 8 MiB L2，每个起始事件前在同一非默认流读写 256 MiB，清缓存耗时排除在事件外。3 次预热后取 9 次独立计时的中位数。在预留私有池后捕获完整 40L / 8L 图，设备分配和新 segment 均为 0。M=24 的 A/B 捕获分别从池内申请张量 82/56 次。replay 的设备分配、新 segment 和张量分配计数均为 0。[基线原始样本](base_cold_full.log) · [优化原始样本](release_cold.log) · [脚本](cold_gate.py)

{table(base,opt)}

**与首次基线一致的独立层循环口径**。每轮执行 5 次完整图 replay，取 5 轮均值的中位数，期间各层轮换不同输入。[首次基线](base.log) · [最终版本]({rd}/release_perf.log) · [脚本](bench.py)

{table(regular,candidate)}

工单 trace 的 M=24 producer 为 `flash_fwd_model1_parpipe_kernel`，本 lane 的 `phase2-base` 实际派发 `flash_fwd_fixed_splitkv_mla_fp8_sparse_kernel`。FP4 使用 `fp4_paged_logits_req6_gfx938`。两者的基线绝对时间有差异，本报告的收益全部来自本 lane 对照。[基线核名](base_graph.log) · [最终核名](release_graph.log)

## 实现与适用范围

- **FlashMLA**。gfx938 上针对 2–8 个请求、MODEL1 H64、主 K128 / 辅 K512、两池 64 槽页的 Sq6 或等价平铺输入。双组 CTA 对每个 split 检查成对 selector 切片及长度，完全匹配时两行共用一次 KV 加载和解量化。同成员异序或局部不一致时，两组转而共用同一行的 KV 计算不同头。六行分成三对。按 split 编排请求，先发长分区，依据 64 CU 容量选择 256 / 512 线程。保留基线的归约分组与块内 MMAC 顺序。关闭 `FLASH_MLA_SQ6_SHARED_KV=0` 回到原 producer。M=24 完全相同的 selector 在广播视图上为 {byshared[4,'broadcast','0']:.4f} → {byshared[4,'broadcast','1']:.4f} ms，在独立存储上为 {byshared[4,'explicit','0']:.4f} → {byshared[4,'explicit','1']:.4f} ms。[共享数据实测](shared_release.log)
- **LightOp / adapter**。32/128-record staging 按对齐的 32 位字搬运 payload 与 scale，保留尾页 slot-zero 填充。六行 producer 从设备上的实时长度划分工作，复用解码片段并以原 FMA 顺序做打包权重归约。Top-512 直接对有效前缀的 logits 建秩键，省去一份全宽 FP32 scores 的分配、转换和写回。proposal、compact、finalize 与最终有序索引变换继续执行。把 `LIGHTOP_FP4_WORD_STAGE`、`LIGHTOP_FP4_REQUEST_GRID`、`LIGHTOP_FP4_PACKED_REDUCE` 和 `LIGHTOP_INDEXER_RAW_TOPK512` 同时设为 `0` 可复原整条链路。环境开关在捕获前读取，切换已捕获的图需重新 capture。[基线与最终 kernel 明细](release_graph.log)
- **未采用的尝试**。改变数学 split 数会造成 BF16 输出超过 1 ULP。跨六行对物理 token 建表并只解量化一次的通用乱序方案通过 40 组精度检查，但 M=24 的 40L 为 5.06 ms，额外的 BF16 暂存和读取抵消了收益。四组 CTA 和直接从内存流式读取 Q 也未改善主口径。[split 精度与耗时](A6_split.log) · [乱序去重精度](A13_L1.log) · [乱序去重耗时](A13_bench.log) · [四组 CTA](A12_bench.log)

## 精度与测试

- **HIP 分配追踪**。对基线与交付二进制分别启用 DTK roctracer 的 17 个设备分配相关 HIP API 回调。已知的 4 KiB `hipMalloc` 在每个进程都触发两次回调（进入、退出）。两轨、五档并发、捕获及重放共 20 个窗口，每个版本全部为 0。捕获使用已预热的图内存池。性能主表使用关闭该追踪时的样本。[追踪实现](hip_alloc_trace.py) · [基线]({rd}/base_hip_alloc.log) · [最终候选]({rd}/hip_alloc.log)
- **跨开关复用 metadata**。保存旧设置生成的 metadata，在新设置下捕获并重放。两种切换方向、五档并发的有效 logits 与基线按位一致，Top-512 索引一致。[复用脚本](metadata_reuse.py) · [结果](metadata_reuse.log)

- A 在 bs=2、3、4、5、8 共 40 组，每组 3 次 replay，对比输出与 LSE 的最大误差均为 **0 ULP**。覆盖广播、显式相同、尾部不匹配、部分重叠、无重叠、平铺、可选参数为空、强制三 split。部分重叠用例在 2048 页（131072 槽）中取样，并在重放前修改 Q、长度、重复槽与 `-1`。相同配置下的杀开关输出也与基线一致。[A 精度]({rd}/l1_a.log)
- B 覆盖全部五档并发、宽 4097 / 131072、32 / 64-record 页、长度 0/1、63/64/65、511/512/513、3072/3073 和尾界。每组比较基线原生扩展以及单独加载的基线 Python staging、选择器。有效 logits 最大误差 **{bmax} ULP**，有序 Top-512 索引差异 **0**（此处的 token 对齐限于索引器，未运行模型生成），无效尾部保留毒值。另测 signed zero、NaN、正负无穷及 cutoff ties。关闭四个开关后有效 logits 按位一致。[B 精度](L1_index_release.log) · [L1 脚本](l1.py)
- 原生 Top-512、FP4 打分与 metadata、32/128-record staging 的 GPU 单测 **297 通过，4 跳过**。CPU 单测 **27 通过**，另有 4 个 subtest 通过。FlashMLA 仓库原有的独立参考通过公开包装入口验证五档并发。未执行整仓所有非相关模型、分布式和服务端测试。[GPU]({rd}/gpu_units.log) · [CPU]({rd}/cpu_units.log) · [FlashMLA 独立参考]({rd}/flash_units.log) · [测试入口](units.sh)
- `adapter-das/ci/l0_gate.py --strict` 两边均退出 1，报告逐行相同。唯一已有失败是 `hcu_adapter/kernels/int8_hip_gemm.py` 的命名。增量失败数为 0。[基线](l0_final_base.log) · [优化](l0_final_opt.log)

## 编译资源

下表列出 M=24 涉及的 producer、Top-512 和小分区 FlashMLA 实例。编译器的 SGPR spill 与每 lane 的 scratch 用量分别记录。运行时 FlashMLA 单组和双组均使用 32 KiB 动态 LDS。包含平铺实例的完整记录见 [资源 CSV](resources.csv)、[FlashMLA 编译](release_flash_resources.log)、[FP4 编译](release_fp4_resources.log)、[Top-512 编译](release_topk_resources.log)。

{chr(10).join(rtable)}

FP4 六行 producer 的 VGPR 从 248 降为 244，SGPR spill 从 22 增至 23。两版 VGPR spill 和 scratch 均为 0，编译器报告每 SIMD 驻留 1 wave。FlashMLA 和表中三个 Top-512 核均无 SGPR/VGPR spill。B13 在 M=30 的常规循环达 3.4388 ms，B14 在 M=24 为 2.7855 ms。A14 在 M=24 为 4.5692 ms。以上候选均未进入补丁。[B13](B13_bench.log) · [B14](B14_bench.log) · [A14](A14_bench.log)

## 补丁与复现

{chr(10).join(notes)}

三个补丁均由 `git diff phase2-base` 导出，通过 `git diff --check`、干净基线文件上的 `git apply --check --verbose`，以及从基线树装入的独立索引上的 `git apply --check --cached`。[基线 SHA、补丁 SHA-256 和检查输出](apply_check.log) · [源码目录审计](source_audit.log)

**从交付补丁独立重建**。在两份全新的 `phase2-base` 源码上应用 17:44 的补丁，使用同一容器重新编译。FlashMLA 的 3 个设备代码对象和 Top-512 代码对象的整个可执行段均逐字节一致。FP4 的 metadata 和全部 5 个 req6 实例的指令也一致，包括 Graph 实际调用的 `<true,true,true>`。首次整段比较发现 FP4 同一翻译单元另有 18 个通用内核的指令字节不同，这些符号未在 M=24 的目标链路中出现。重建版本同样通过五档 B 轨 L1，FP4 scorer / metadata 单测 280 通过、4 跳过。重建后 M=24 的显式 Cold-L2 为 A {audited[4,'A']['median_ms']:.4f} ms、B {audited[4,'B']['median_ms']:.4f} ms。主表保留最初与交付哈希关联的测量。[独立构建脚本](rebuild_patches.sh) · [含首次整段比较的原始日志]({rd}/patch_rebuild.log) · [逐符号核验]({rd}/patch_code_comparison.log) · [重建 L1]({rd}/rebuild_l1_b.log) · [重建 GPU 单测]({rd}/rebuild_fp4_units.log) · [重建 Cold-L2]({rd}/rebuild_cold.log)

在指定交付目录执行 `bash reproduce.sh`，输出进入新建的 reproduce 子目录。脚本先从三个本地基线树导出源文件，按 gfx938、COV=6、CXX11 ABI=1 重建本轮涉及的 GPU 扩展，再比较优化版本。构建采用目标翻译单元的隔离 overlay，LightOp 使用最小 pybind 绑定验证新增符号。其他扩展符号沿用容器预装版本。未执行完整 wheel 打包。独立重建扩展与首次保存的基线扩展在五档并发的输出按位一致。所有设备入口均经 nmz30 容器，检查 HCU[0] 空闲、固定可见设备和缓存路径。[复现入口](reproduce.sh) · [远端执行入口](remote.sh) · [独立基线重建](build_base_audit.log) · [基线交叉校验](base_oracle_check.log) · [源码与二进制哈希]({rd}/manifest.log)
'''
(d/'SUMMARY.md').write_text(s)
