import functools
import os
import re
import subprocess

def adb_shell(cmd):
    # 执行cmd命令，如果成功，返回(0, 'xxx')；如果失败，返回(1, 'xxx')
    res = subprocess.Popen(cmd, shell=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) # 使用管道
    result = res.stdout.read()  # 获取输出结果
    res.wait()  # 等待命令执行完成
    res.stdout.close() # 关闭标准输出
    return result

@functools.lru_cache(maxsize=1)
def get_gfx():
    gfx = os.getenv("GPU_ARCHS", "native")
    if gfx == "native":
        try:
            result = subprocess.run(
                ["rocminfo"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            output = result.stdout
            for line in output.split("\n"):
                if "gfx" in line.lower():
                    return line.split(":")[-1].strip()
        except Exception as e:
            raise RuntimeError(f"Get GPU arch from rocminfo failed {str(e)}")
    elif ";" in gfx:
        gfx = gfx.split(";")[-1]
    return gfx

gfx = get_gfx()
DEEPGEMM_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEEPGEMM_ASM_DIR = f"{DEEPGEMM_ROOT_DIR}/hsa/{gfx}/"
os.environ["DEEPGEMM_ASM_DIR"] = DEEPGEMM_ASM_DIR

@functools.lru_cache(maxsize=1)
def get_CUs():
    try:
        result = subprocess.run(
            ["rocminfo"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    counts = set()
    for agent in re.split(r"(?m)^\s*Agent\s+\d+\s*$", result.stdout):
        if not re.search(r"(?m)^\s*Name:\s*gfx\w+", agent):
            continue
        match = re.search(r"(?m)^\s*Compute Unit:\s*(\d+)\s*$", agent)
        if not match or int(match.group(1)) <= 0:
            return None
        counts.add(str(int(match.group(1))))
    return counts.pop() if len(counts) == 1 else None
CUs = get_CUs()
if CUs is not None:
    os.environ.setdefault("DEEPGEMM_GPU_CUS", CUs)
