"""Exchange ghost rows through multiprocessing queues after each stencil generation."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import time

import lab
import stencil


def configure(top_in, bottom_in):
    global top, bottom
    top, bottom = top_in, bottom_in


def stripe(args):
    rank, p, region = args
    start = lab.begin()
    rows = len(region)//stencil.WIDTH
    src = bytearray(region)
    dst = bytearray(len(src))
    w = stencil.WIDTH
    exchange = 0
    for _ in range(stencil.STEPS):
        if p > 1:
            tic = time.perf_counter_ns()
            # Exactly one producer and one consumer for each directional FIFO.
            top[(rank+1) % p].put(bytes(src[-w:]))
            bottom[(rank-1) % p].put(bytes(src[:w]))
            north = top[rank].get(timeout=300)
            south = bottom[rank].get(timeout=300)
            exchange += time.perf_counter_ns()-tic
            stencil.advance(src, dst, 0, rows, north, 0, south, 0)
        else:
            stencil.advance(src, dst, 0, rows, src, len(src)-w, src, 0)
        src, dst = dst, src
    worker = lab.finish(start)
    worker.update(rank=rank, rows=rows, exchange_ns=exchange,
                  sent_bytes=2*w*stencil.STEPS if p > 1 else 0)
    return src, worker


def run(p, height, mode, seed):
    grid = stencil.initial(height, seed)
    w = stencil.WIDTH
    tasks = [(i, p, grid[(height*i//p)*w:(height*(i+1)//p)*w]) for i in range(p)]
    top_in = [lab.CTX.Queue() for _ in range(p)] if p > 1 else []
    bottom_in = [lab.CTX.Queue() for _ in range(p)] if p > 1 else []
    try:
        with ProcessPoolExecutor(p, mp_context=lab.CTX, initializer=configure,
                                 initargs=(top_in, bottom_in)) as pool:
            results = list(pool.map(stripe, tasks))
    finally:
        for channel in top_in+bottom_in:
            channel.close()
            channel.join_thread()
    digest = hashlib.sha256()
    for part, _ in results:
        digest.update(part)
    return digest.hexdigest(), [wkr for _, wkr in results], {
        "height": height, "width": w, "steps": stencil.STEPS,
        "messages": 2*p*stencil.STEPS if p > 1 else 0}


if __name__ == "__main__":
    lab.run_phase(2, run)
