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
