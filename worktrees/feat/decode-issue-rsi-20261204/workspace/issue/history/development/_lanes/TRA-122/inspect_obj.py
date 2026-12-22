import os, subprocess, tempfile, sys
obj = sys.argv[1]
with tempfile.TemporaryDirectory() as d:
    fb = os.path.join(d, "fb.bin")
    co = os.path.join(d, "dev.co")
    subprocess.check_call(["/opt/dtk/aillvm/bin/llvm-objcopy", f"--dump-section=.hip_fatbin={fb}", obj])
    tgts = subprocess.check_output(["/opt/dtk/aillvm/bin/clang-offload-bundler", "-type=o", f"-input={fb}", "-list"], text=True).splitlines()
    tgt = [t for t in tgts if "gfx938" in t][0]
    print("Target:", tgt)
    subprocess.check_call(["/opt/dtk/aillvm/bin/clang-offload-bundler", "-type=o", f"-input={fb}", f"-targets={tgt}", f"-output={co}", "-unbundle"])
    out = subprocess.check_output(["/opt/dtk/aillvm/bin/llvm-readelf", "--notes", co], text=True, errors="ignore")
    for blk in out.split("- .args:")[1:]:
        name = [l.strip() for l in blk.splitlines() if ".name:" in l]
        stats = [l.strip() for l in blk.splitlines() if any(k in l for k in ["vgpr_count", "sgpr_count", "agpr_count", "private_segment_fixed_size", "group_segment_fixed_size"])]
        if name and "MASKED" in name[0]:
            dem = subprocess.check_output(["c++filt", name[0].split()[-1]], text=True).strip()
            if "bfloat16" in dem:
                print(dem.split("(")[0])
                print("  " + ", ".join(stats))
