import os, subprocess, tempfile, sys
so = sys.argv[1]
substr = sys.argv[2]
with tempfile.TemporaryDirectory() as d:
    fb = os.path.join(d, "fb.bin")
    co = os.path.join(d, "dev.co")
    subprocess.check_call(["/opt/dtk/aillvm/bin/llvm-objcopy", f"--dump-section=.hip_fatbin={fb}", so])
    tgts = subprocess.check_output(["/opt/dtk/aillvm/bin/clang-offload-bundler", "-type=o", f"-input={fb}", "-list"], text=True).splitlines()
    tgt = [t for t in tgts if "gfx938" in t][0]
    subprocess.check_call(["/opt/dtk/aillvm/bin/clang-offload-bundler", "-type=o", f"-input={fb}", f"-targets={tgt}", f"-output={co}", "-unbundle"])
    out = subprocess.check_output(["/opt/dtk/aillvm/bin/llvm-objdump", "-d", "--demangle", co], text=True, errors="ignore")
    lines = out.splitlines()
    in_fn = False
    cnt = 0
    for l in lines:
        if substr in l and ">:" in l:
            in_fn = True
            print("=== " + l)
            cnt = 0
            continue
        if in_fn:
            if ">:" in l and not l.startswith(" "):
                break
            print(l)
            cnt += 1
            if cnt > 220:
                print("... truncated ...")
                break
