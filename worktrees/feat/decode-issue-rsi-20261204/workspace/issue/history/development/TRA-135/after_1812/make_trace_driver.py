"""Derive the instrumentation-only twin of the frozen chain harness."""
from pathlib import Path
import hashlib
import sys

source, dest = map(Path, sys.argv[1:3])
s = source.read_text()
print(source, hashlib.sha256(s.encode()).hexdigest())
for old, new in [
    ("if m == 24 and not args.timing_only:", "if m == 48 and not args.timing_only:"),
    ("assert world == 1 or (world == 2 and args.timing_only)", "assert world == 2 and os.getenv('EXTERNAL_HIPPROF') == '1'"),
]:
    assert s.count(old) == 1
    s = s.replace(old, new)
dest.write_text(s)
