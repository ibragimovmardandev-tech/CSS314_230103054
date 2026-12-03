"""Random-shifted Halton trajectories for a discretized Brownian path integral."""
import hashlib
import math
import random
import struct
import bench

PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)


def radical_inverse(i, base):
    answer, scale = 0.0, 1.0/base
    while i:
        i, digit = divmod(i, base)
        answer += digit*scale
        scale /= base
    return answer


def worker(worker_id, size):
    bench.gate.wait(timeout=600)
    host, login = bench.identity()
    seed = hashlib.sha256(f"{host}:{login}:{worker_id}".encode()).hexdigest()
    rng = random.Random(int(seed, 16))
    shifts = [rng.random() for _ in PRIMES]
    steps = len(PRIMES)//2
    def paths():
        for i in range(1,size+1):
            x = area = 0.0
            for j in range(0,len(PRIMES),2):
                u = (radical_inverse(i,PRIMES[j])+shifts[j]) % 1.0
                v = (radical_inverse(i,PRIMES[j+1])+shifts[j+1]) % 1.0
                dx = math.sqrt(-2*math.log(max(u,2**-53))/steps)*math.cos(math.tau*v)
                area += (x*x+(x+dx)**2)/(2*steps)
                x += dx
            yield math.exp(-area)
    return math.fsum(paths()), bench.stats(bench.initial)


def reduce_results(values):
    digest = hashlib.sha256(b"".join(struct.pack(">d",v) for v in values)).hexdigest()
    return digest, dict(sum_payoffs=math.fsum(values))


def run(p, size, mode):
    r = bench.pooled(p,size,mode,worker,reduce_results)
    r["integral_estimate"] = r["sum_payoffs"]/(p*size)
    return r


if __name__ == "__main__":
    bench.main(1,run,40000)
