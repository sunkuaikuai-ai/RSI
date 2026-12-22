"""Run a verification entry point with independently rebuilt extension modules."""
from pathlib import Path
import runpy
import sys
from hashlib import sha256

folder = (Path('py_overlay') / sys.argv[1]).resolve()
assert folder.parent == Path('py_overlay').resolve() and folder.name.startswith('audit.')
target = sys.argv[2]
sys.argv = sys.argv[2:]
sys.path.insert(0, str(folder))
import flash_mla._tra134_flashmla as flash
import lightop._tra134_lightop as light
for mod in (flash, light):
    path = Path(mod.__file__).resolve()
    assert path.is_relative_to(folder), path
    print('audit library', sha256(path.read_bytes()).hexdigest(), path, flush=True)
if target == 'pytest':
    import pytest
    raise SystemExit(pytest.main(sys.argv[1:]))
runpy.run_path(target, run_name='__main__')
