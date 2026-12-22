import importlib.util
import sys
from pathlib import Path
sys.path.insert(0, str(Path('../../TRA-134').resolve()))
import bench
import l1
p=next(Path('build_flashmla/A14').glob('_tra134*.so'))
spec=importlib.util.spec_from_file_location('trial.'+p.name.split('.')[0],p)
api=importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)
bench.fm.sparse_decode_fwd=api.sparse_decode_fwd
if sys.argv[1:] == ['l1']:
    bench.torch.manual_seed(134)
    l1.check_a()
else:
    bench.main()
