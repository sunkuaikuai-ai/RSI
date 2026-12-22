"""Verify frozen patches, loaded files, build receipts, and measurement identities."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile

dev = Path(__file__).resolve().parent
lane = (dev.parent / '_lanes/TRA-134').resolve()
parser = argparse.ArgumentParser()
parser.add_argument('resumed', type=Path)
args = parser.parse_args()
resumed = args.resumed.resolve()
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def git(repo, *args, **kwargs):
    return subprocess.check_output(['git', '-C', str(repo), *args], **kwargs)

def receipt(log):
    return {Path(path).name: checksum for checksum, path in
            re.findall(r'^([\da-f]{64})  (.+)$', log.read_text(), re.M)}

sources = {}
for repo in ('flashmla', 'lightop', 'adapter-das'):
    root = lane / repo
    patch = dev / (repo + '_inc.patch')
    assert git(root, 'diff', 'phase2-base') == patch.read_bytes()
    with tempfile.TemporaryDirectory(dir=lane/'ext_cache') as tmp:
        temp = Path(tmp)
        env = dict(os.environ, GIT_INDEX_FILE=str(temp/'index'))
        git(root, 'read-tree', 'phase2-base', env=env)
        git(root, 'apply', '--check', '--cached', str(patch), env=env)
        # Materialize the actual changed files from the base, then compare the
        # result of applying the delivered bytes to the measured source tree.
        files = git(root,'diff','--name-only','phase2-base').decode().splitlines()
        for name in files:
            target = temp / name
            target.parent.mkdir(parents=True, exist_ok=True)
            obj = 'phase2-base:' + name
            if subprocess.run(['git','-C',str(root),'cat-file','-e',obj],
                              stderr=subprocess.DEVNULL).returncode == 0:
                target.write_bytes(git(root,'show',obj))
        env['GIT_CEILING_DIRECTORIES'] = str(temp.parent)
        git(temp, 'apply', '--check', str(patch), env=env)
        git(temp, 'apply', str(patch), env=env)
        for name in files:
            assert (temp/name).read_bytes() == (root/name).read_bytes()
            sources[name.rsplit('/',1)[-1]] = digest(root/name)
            print('source',sources[name.rsplit('/',1)[-1]],repo+'/'+name)
    print('PASS',repo,'base',git(root,'rev-parse','phase2-base').decode().strip(),'patch',digest(patch))
built = receipt(dev/'build_index_release.log')
for name, sig in sources.items():
    if name in built:
        assert built[name] == sig
loaded = receipt(resumed/'loaded.log')
for name in ('fp4_staging_triton.py','indexer_topk_lightop.py'):
    assert loaded[name] == sources[name]
for package in ('flash_mla','lightop'):
    binary, = (lane/'py_overlay'/package).glob('_tra134*.so')
    sig = digest(binary)
    assert sig == built[binary.name] == loaded[binary.name]
    # Each measurement records both the oracle and overlay paths; match the
    # whole relative path because baseline and candidate share a filename.
    witness = sig+'  '+str(binary.relative_to(lane))
    for p in [dev/'release_cold.log',dev/'release_graph.log',dev/'L1_index_release.log',
              resumed/'l1_a.log',resumed/'hip_alloc.log',resumed/'release_perf.log',
              resumed/'gpu_units.log',resumed/'cpu_units.log',resumed/'flash_units.log']:
        assert witness in p.read_text(),p
    print('PASS final capture, timings, L1 and units',sig,binary.relative_to(lane))
for repo in ('flashmla','lightop'):
    obj, = (lane/('build_'+repo)).glob('_tra134*.so')
    witness = digest(obj)+'  '+str(obj.relative_to(lane))
    for p in [dev/'base_cold_full.log',dev/'release_cold.log',resumed/'base_hip_alloc.log']:
        assert witness in p.read_text(),p
    print('PASS saved baseline oracle',digest(obj),obj.relative_to(lane))
