"""Skewed Collatz batches with static blocks or lock-protected work-stealing queues."""
from array import array
from concurrent.futures import ProcessPoolExecutor
import time

import lab


def score(i, size, salt):
    # In sorted order, approximately 1/k of the items contain at least k batches.
    batches = min(128, size//(size-i))
    steps_sum = 0
    for j in range(16*batches):
        n = 1 + ((i*1664525 + j*1013904223 + salt) & 0x7fffffff)
        steps = 0
        while n > 1 and steps < 1500:
            n = 3*n+1 if n & 1 else n >> 1
            steps += 1
        steps_sum += steps
    return steps_sum


def chunk_size(mode, size, p):
    if mode == "static" or mode == "serial":
        return size//p
    if mode == "medium":
        return max(1, size//(8*p))
    return 1


def configure(shared_bounds, shared_locks, barrier):
    global bounds, locks, gate
    bounds, locks, gate = shared_bounds, shared_locks, barrier


def claim(victim, owner, chunk):
    # Each queue contains an integer interval. Pop locally from the front,
    # steal from the back. A claim transfers exclusive ownership of all items.
    with locks[victim]:
        lo, hi = bounds[2*victim], bounds[2*victim+1]
        if lo >= hi:
            return None
        if owner == victim:
            stop = min(hi, lo+chunk)
            bounds[2*victim] = stop
            return lo, stop
        first = max(lo, hi-chunk)
        bounds[2*victim+1] = first
        return first, hi


def batch(args):
    rank, p, size, mode, seed = args
    start = lab.begin()
    if p > 1:
        gate.wait(timeout=300)
    salt = int(seed[:8], 16)
    chunk = chunk_size(mode, size, p)
    output = array("Q")
    claims = steals = queue_ns = iterations = 0

    def process(lo, hi):
        nonlocal claims, iterations
        claims += 1
        for i in range(lo, hi):
            value = score(i, size, salt)
            output.extend((i, value))
            iterations += value

    if mode in ("static", "serial"):
        process(rank*size//p, (rank+1)*size//p)
    else:
        for shift in range(p):
            victim = (rank+shift) % p
            while True:
                tic = time.perf_counter_ns()
                span = claim(victim, rank, chunk)
                queue_ns += time.perf_counter_ns()-tic
                if span is None:
                    break
                steals += int(victim != rank)
                process(*span)
    worker = lab.finish(start)
    worker.update(rank=rank, items=len(output)//2, chunks=claims, stolen=steals,
                  claim_ns=queue_ns, collatz_steps=iterations)
    return output, worker


def run(p, size, mode, seed):
    args = [(rank, p, size, mode, seed) for rank in range(p)]
    if p == 1:
        results = [batch(args[0])]
    else:
        limits = [value for i in range(p) for value in (i*size//p, (i+1)*size//p)]
        spans = lab.CTX.RawArray("q", limits)
        locks = [lab.CTX.Lock() for _ in range(p)]
        with ProcessPoolExecutor(p, mp_context=lab.CTX, initializer=configure,
                                 initargs=(spans, locks, lab.CTX.Barrier(p))) as pool:
            results = list(pool.map(batch, args))
    values = array("Q", [0])*size
    seen = bytearray(size)
    for output, _ in results:
        for j in range(0, len(output), 2):
            i = output[j]
            if seen[i]:
                raise RuntimeError(f"Duplicate work item {i}")
            seen[i] = 1
            values[i] = output[j+1]
    if not all(seen):
        raise RuntimeError("Missing work items")
    return lab.digest_values(values), [w for _, w in results], {
        "chunksize": chunk_size(mode, size, p), "items": size}


if __name__ == "__main__":
    lab.run_phase(4, run)
