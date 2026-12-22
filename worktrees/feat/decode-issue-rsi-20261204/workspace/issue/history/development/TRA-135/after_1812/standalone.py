"""Benchmark standalone and concurrent branches without setting the CT overlap scope."""
import bench_ab
for m in (12,18,24,30,48):
    bench_ab.measure(m,0,40,None,None)
