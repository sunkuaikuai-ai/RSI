"""Warm each provider on the same stream and schedule that will be captured."""
from pathlib import Path
import sys
dev,lane=map(Path,sys.argv[1:])
for flavor,src in (("plain",dev/"chain.py"),("scoped",lane/"ext_cache/chain_1812_scoped.py")):
    code=src.read_text()
    marker='        layer(0,"aux")'
    assert code.count(marker)==1
    (lane/f"ext_cache/chain_1812_warm_{flavor}.py").write_text(code.replace(marker,'        layer(0,args.modes[0])'))
