"""Forty full-buffer read/modify/write sweeps on private unsigned 64-bit arrays."""
from array import array
import hashlib
import math
import random
import bench

MASK = (1 << 64)-1


def worker(worker_id, size):
    bench.gate.wait(timeout=600)
    rng = random.Random(2048+worker_id)
    buf = array("Q",[rng.getrandbits(64)])*size
    for sweep in range(40):
        stride = rng.randrange(1,size)
        while math.gcd(stride,size) != 1:
            stride = stride % (size-1)+1
        j = rng.randrange(size)
        salt = rng.getrandbits(64)
        for _ in range(size):
            x = buf[j]
            buf[j] = ((x ^ (x >> 29) ^ salt)*0x9E3779B185EBCA87+j) & MASK
            j += stride
            if j >= size:
                j -= size
    return hashlib.sha256(memoryview(buf).cast("B")).digest(), bench.stats(bench.initial)


def run(p,size,mode):
    r = bench.pooled(p,size,mode,worker,bench.combine)
    r.update(sweeps=40, buffer_bytes_per_worker=8*size,
             logical_gb_s=(16*size*40*p)/r["parallel_ns"])
    return r


if __name__ == "__main__":
    bench.main(2,run,65536)
