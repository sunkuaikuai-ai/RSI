"""Capture the existing production dispatch-mode launch between split send and receive."""
import os
from pathlib import Path
import sys
src, out = map(Path, sys.argv[1:])
code=src.read_text()
marker="        recv()\n        if mode==\"combine\":"
assert code.count(marker)==1
out.write_text(code.replace(marker, '        if mode=="dispatch":\n            sh=fork()\n'+marker))
