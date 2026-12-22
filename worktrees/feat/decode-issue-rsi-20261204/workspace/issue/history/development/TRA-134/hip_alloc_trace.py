"""Count HIP device-allocation API callbacks inside explicit graph windows."""
from collections import Counter
import ctypes as C
from contextlib import contextmanager

# ACTIVITY_DOMAIN_HIP_API from DTK roctracer/include/ext/prof_protocol.h.
HIP_API = 3
CALLBACK = C.CFUNCTYPE(None, C.c_uint32, C.c_uint32, C.c_void_p, C.c_void_p)
NAMES = ('hipMalloc', 'hipMallocPitch', 'hipMalloc3D', 'hipMalloc3DArray',
         'hipMallocArray', 'hipMallocMipmappedArray', 'hipArrayCreate', 'hipArray3DCreate',
         'hipMipmappedArrayCreate', 'hipMallocManaged', 'hipExtMallocManaged',
         'hipExtMallocWithFlags', 'hipMemAllocPitch', 'hipMallocAsync',
         'hipMallocFromPoolAsync', 'hipMemCreate', 'hipGraphAddMemAllocNode')

class AllocationTrace:
    def __init__(self):
        self.lib = C.CDLL('/opt/dtk/lib/libroctracer64.so')
        self.counter = Counter()
        self.active = False
        self.ops = {}
        self.callback = CALLBACK(self._record)
        for name in NAMES:
            op, kind = C.c_uint32(), C.c_uint32()
            assert self.lib.roctracer_op_code(HIP_API, name.encode(), C.byref(op), C.byref(kind)) == 0, name
            assert self.lib.roctracer_enable_op_callback(HIP_API, op.value, self.callback, None) == 0, name
            self.ops[op.value] = name
        hip = C.CDLL('/opt/dtk/lib/libamdhip64.so')
        ptr = C.c_void_p()
        self.active = True
        assert hip.hipMalloc(C.byref(ptr), C.c_size_t(4096)) == 0
        self.active = False
        assert hip.hipFree(ptr) == 0 and self.counter['hipMalloc'] > 0, self.counter
        print('HIP allocation trace positive control', dict(self.counter), flush=True)

    def _record(self, domain, op, data, arg):
        if self.active:
            self.counter[self.ops[op]] += 1

    @contextmanager
    def window(self, track, bs, phase):
        self.counter.clear()
        self.active = True
        try:
            yield
        finally:
            self.active = False
        assert not self.counter, (track, bs, phase, self.counter)
        print(f'HIP allocation API callbacks track={track} bs={bs} phase={phase} count=0', flush=True)

    def close(self):
        for op in self.ops:
            assert self.lib.roctracer_disable_op_callback(HIP_API, op) == 0
