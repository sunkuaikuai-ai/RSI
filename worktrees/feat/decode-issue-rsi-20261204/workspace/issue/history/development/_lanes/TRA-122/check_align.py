import os; LANE = os.path.dirname(os.path.abspath(__file__))
import torch, deepgemm, importlib.util

so_path = f"{LANE}/proto_v3.so"
spec = importlib.util.spec_from_file_location("proto_v3", so_path)
p3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p3)

device = torch.device("cuda:0")
E, M_pad, K13, N13, K2, N2 = 48, 2048, 5120, 4608, 2304, 5120
counts = torch.full((E,), 4, dtype=torch.int32, device=device)
cfg_stock = {"MODE": 1162, "PERSISTENT_MULTIPLIER": 8}

def bench(fn, iters=25):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    for _ in range(5): g.replay()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters): g.replay()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters

a1 = torch.randint(-127, 127, (E, M_pad, K13), dtype=torch.int8, device=device)
a1s = torch.rand((E, M_pad, 1), dtype=torch.float32, device=device)
out13 = torch.empty((E, M_pad, N13), dtype=torch.bfloat16, device=device)
ws_act = torch.empty((E, M_pad, K2), dtype=torch.bfloat16, device=device)
mid_i8 = torch.empty((E, M_pad, K2), dtype=torch.int8, device=device)
mid_s  = torch.empty((E, M_pad, 1), dtype=torch.float32, device=device)
ra = torch.zeros((E * M_pad,), dtype=torch.int32, device=device)
td = torch.zeros((E * (M_pad // 16),), dtype=torch.int32, device=device)
w13s = torch.rand((E, N13, 1), dtype=torch.float32, device=device)

pads = []
for trial in range(5):
    if trial > 0:
        pads.append(torch.empty((64 * 1024 * 1024,), dtype=torch.int8, device=device)) # +64MB shift
    w13 = deepgemm.pack_w4a8_moe_hipc_weight(torch.randint(-128, 127, (E, N13, K13 // 2), dtype=torch.int8, device=device))
    w13_n32 = deepgemm.view_w4a8_moe_hipc_weight_n32_layout(w13)
    ptr = w13.data_ptr()
    st = bench(lambda: deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc((a1, a1s), (w13_n32, w13s), out13, counts, 16, config=cfg_stock))
    p8 = bench(lambda: p3.run_v3(a1, w13, out13, mid_i8, mid_s, a1s, w13s, counts, ra, td, 10.0, 4, 128))
    f8 = bench(lambda: p3.run_v3(a1, w13, ws_act, mid_i8, mid_s, a1s, w13s, counts, ra, td, 10.0, 12, 128))
    print(f"Trial {trial}: ptr=0x{ptr:x} (mod64M={ptr%(64<<20)//(1<<20):2d}M) | Stock={st:6.2f}us | P_8W={p8:6.2f}us ({p8-st:+6.2f}) | F_8W={f8:6.2f}us ({f8-st:+6.2f})")
    del w13, w13_n32
