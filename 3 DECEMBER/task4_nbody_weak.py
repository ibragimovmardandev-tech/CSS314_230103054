"""All ordered particle pairs, 25 synchronous softened-gravity timesteps."""
from array import array
import hashlib
import math
from multiprocessing.shared_memory import SharedMemory
import random
import bench

STEPS = 25
DT = 0.002


def initial_state(n):
    rng = random.Random(704)
    pos = array("d",(rng.uniform(-1,1) for _ in range(3*n)))
    vel = array("d",(rng.uniform(-0.01,0.01) for _ in range(3*n)))
    return pos,vel


def evolve(pos,vel,new_pos,new_vel,lo,hi,offset):
    n = len(pos)//3
    for i in range(lo,hi):
        a = 3*i
        x,y,z = pos[a],pos[a+1],pos[a+2]
        ax = ay = az = 0.0
        for j in range(0,3*n,3):
            if j == a:
                continue
            dx,dy,dz = pos[j]-x,pos[j+1]-y,pos[j+2]-z
            r2 = dx*dx+dy*dy+dz*dz+1e-4
            inv = 1.0/(r2*math.sqrt(r2))
            ax += dx*inv
            ay += dy*inv
            az += dz*inv
        dest = a-offset
        for k,(coord,acc) in enumerate(((x,ax),(y,ay),(z,az))):
            v = vel[a+k]+DT*acc/n
            new_vel[dest+k] = v
            new_pos[dest+k] = coord+DT*v


def ipc_step(args):
    lo,hi,pos,vel,last = args
    bench.gate.wait(timeout=600)
    next_pos = array("d",[0.0])*(3*(hi-lo))
    next_vel = array("d",[0.0])*len(next_pos)
    evolve(pos,vel,next_pos,next_vel,lo,hi,3*lo)
    return next_pos,next_vel,bench.stats(bench.initial) if last else None


def shm_loop(args):
    name,n,lo,hi = args
    block = SharedMemory(name=name)
    raw = block.buf.cast("d")
    length = 3*n
    banks = [raw[i*length:(i+1)*length] for i in range(4)]
    try:
        for step in range(STEPS):
            src = (step%2)*2
            dst = 2-src
            evolve(banks[src],banks[src+1],banks[dst],banks[dst+1],lo,hi,0)
            bench.gate.wait(timeout=600)
        return bench.stats(bench.initial)
    except BaseException:
        bench.gate.abort()
        raise
    finally:
        for view in banks:
            view.release()
        raw.release()
        block.close()


def run(p,base,mode):
    parent = bench.usage()
    t0 = bench.CLOCK()
    n = round(math.sqrt(p)*base)
    spans = [(i*n//p,(i+1)*n//p) for i in range(p)]
    pos,vel = initial_state(n)
    block = None
    try:
        if mode == "shm":
            block = SharedMemory(create=True,size=4*len(pos)*8)
            block.buf[:len(pos)*8] = memoryview(pos).cast("B")
            block.buf[len(pos)*8:len(pos)*16] = memoryview(vel).cast("B")
        with bench.CTX.Pool(p,initializer=bench.initialize,
                            initargs=(bench.CTX.Barrier(p),)) as pool:
            pids = pool.map(bench.ready,range(p),chunksize=1)
            t1 = bench.CLOCK()
            if mode == "ipc":
                for step in range(STEPS):
                    parts = pool.map(ipc_step,[(lo,hi,pos,vel,step==STEPS-1)
                                     for lo,hi in spans],chunksize=1)
                    for (lo,hi),(xs,vs,_) in zip(spans,parts):
                        pos[3*lo:3*hi],vel[3*lo:3*hi] = xs,vs
                workers = [item[2] for item in parts]
            else:
                workers = pool.map(shm_loop,[(block.name,n,lo,hi) for lo,hi in spans],
                                   chunksize=1)
            t2 = bench.CLOCK()
            h = hashlib.sha256()
            if mode == "shm":
                width = len(pos)*16
                idx = (STEPS%2)*width
                h.update(block.buf[idx:idx+width])
            else:
                h.update(memoryview(pos).cast("B"))
                h.update(memoryview(vel).cast("B"))
            pool.close()
            pool.join()
    finally:
        if block is not None:
            block.close()
            block.unlink()
    return bench.row(pids,workers,parent,[t0,t1,t2,bench.CLOCK()],h.hexdigest(),
                     particles=n,steps=STEPS,pair_evaluations=STEPS*n*(n-1))


if __name__ == "__main__":
    bench.main(4,run,256,exponent=2)
