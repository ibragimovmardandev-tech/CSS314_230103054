"""Double-buffered shared grid with one barrier per step and a stripe-padding control."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
from multiprocessing.shared_memory import SharedMemory
import statistics
import time

import lab
import stencil


def set_barrier(barrier):
    global gate
    gate = barrier


def stripe(args):
    rank, name, rows, starts, bank_bytes = args
    start = lab.begin()
    shm = SharedMemory(name=name)
    src = shm.buf[:bank_bytes]
    dst = shm.buf[bank_bytes:2*bank_bytes]
    p = len(rows)
    before = (rank-1) % p
    after = (rank+1) % p
    north_at = starts[before] + (rows[before]-1)*stencil.WIDTH
    wait_ns = 0
    try:
        for _ in range(stencil.STEPS):
            stencil.advance(src, dst, starts[rank], rows[rank],
                            src, north_at, src, starts[after])
            tic = time.perf_counter_ns()
            gate.wait(timeout=300)
            wait_ns += time.perf_counter_ns()-tic
            src, dst = dst, src
    except BaseException:
        gate.abort()
        raise
    finally:
        src.release()
        dst.release()
        shm.close()
    worker = lab.finish(start)
    worker.update(rank=rank, rows=rows[rank], barrier_wait_ns=wait_ns)
    return worker


def align(n, line):
    return ((n+line-1)//line)*line


def run(p, height, mode, seed):
    w = stencil.WIDTH
    line = stencil.cache_line_size()
    sizes = [(i+1)*height//p-i*height//p for i in range(p)]
    starts = []
    cursor = 0
    for size in sizes:
        if mode == "aligned":
            cursor = align(cursor, line)
        starts.append(cursor)
        cursor += size*w
    bank = align(cursor, line)
    grid = stencil.initial(height, seed)
    block = SharedMemory(create=True, size=2*bank)
    try:
        logical = 0
        for offset, rows in zip(starts, sizes):
            length = rows*w
            block.buf[offset:offset+length] = grid[logical:logical+length]
            logical += length
        args = [(i, block.name, sizes, starts, bank) for i in range(p)]
        with ProcessPoolExecutor(p, mp_context=lab.CTX, initializer=set_barrier,
                                 initargs=(lab.CTX.Barrier(p),)) as pool:
            workers = list(pool.map(stripe, args))
        final = (stencil.STEPS % 2)*bank
        digest = hashlib.sha256()
        for offset, rows in zip(starts, sizes):
            digest.update(block.buf[final+offset:final+offset+rows*w])
    finally:
        block.close()
        block.unlink()
    return digest.hexdigest(), workers, {"height": height, "width": w, "steps": stencil.STEPS,
        "barriers": stencil.STEPS, "cache_line_bytes": line, "bank_bytes": bank,
        "stripe_offsets": starts, "unaligned_boundaries": sum(offset % line != 0 for offset in starts)}


def comparison(ipc, shared):
    lines = ["Task 2 vs Task 3, median Karp-Flatt e(p)",
             "  p      IPC    packed   aligned   IPC-packed   packed/aligned time"]
    for p in (2, 4, 8):
        def subset(rows, mode):
            return [r for r in rows if r["p"] == p and r["mode"] == mode]
        groups = (subset(ipc, "ipc"), subset(shared, "packed"), subset(shared, "aligned"))
        a, b, c = [statistics.median(r["karp_flatt"] for r in group) for group in groups]
        ratio = statistics.median(r["tp_ns"] for r in groups[1])/groups[2][0]["tp_ns"]
        lines.append(f"{p:3} {a:8.4f} {b:8.4f} {c:9.4f} {a-b:12.4f} {ratio:21.3f}")
    return lines


if __name__ == "__main__":
    lab.run_phase(3, run)
