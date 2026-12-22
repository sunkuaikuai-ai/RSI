#!/usr/bin/env bash
set -euo pipefail
# Restrict the unchanged vendor module's hardcoded Path.home-based DSO cache
# to this lane, including fresh interpreters spawned by its tests.
box="$LANE/ext_cache/vendor_test_env_product1812"
mkdir -p "$box"
cat > "$box/sitecustomize.py" <<'PY'
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import sys

class CachePath(type(Path())):
    @classmethod
    def home(cls):
        return Path(os.environ["LANE"])/"ext_cache"

class VendorLoader(importlib.machinery.SourceFileLoader):
    def exec_module(self,module):
        super().exec_module(module)
        module.Path=CachePath

class CacheRedirect(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path,target=None):
        if fullname=="hcu_adapter.kernels.int8_scaled_mm_cpp":
            spec=importlib.machinery.PathFinder.find_spec(fullname,path)
            spec.loader=VendorLoader(fullname,spec.origin)
            return spec
sys.meta_path.insert(0,CacheRedirect())
PY
export PYTHONPATH="$box:$PYTHONPATH"
cd "$LANE/bridge_1812/adapter-das"
exec python3 -m pytest -q -p no:cacheprovider --basetemp="$LANE/ext_cache/tmp/vendor_pytest_$$" tests/kernels/test_int8_scaled_mm_cpp.py tests/adapter/test_int8_scaled_mm_capture_contract.py tests/adapter/test_vllm_scaled_mm_bridge.py tests/adapter/test_vllm_scaled_mm_failed_shapes.py
