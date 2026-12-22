import torch
_orig = torch.cuda.get_device_properties
def _fake_props(dev='cuda'):
    if not torch.cuda.is_available():
        class P:
            gcnArchName = 'gfx938:sramecc+:xnack-'
            multi_processor_count = 80
            total_memory = 64 * 1024**3
        return P()
    return _orig(dev)
torch.cuda.get_device_properties = _fake_props
