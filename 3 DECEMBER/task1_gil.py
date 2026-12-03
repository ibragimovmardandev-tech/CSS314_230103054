"""Fixed-size prime-gap, modular exponentiation and SHA-256 proof-of-work kernel."""
from array import array
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import math
import threading

import lab

WINDOW = 256
MODULUS = 2**61 - 1


def small_primes():
    flags = bytearray([1]) * 258
    flags[:2] = b"\x00\x00"
    for i in range(2, math.isqrt(257)+1):
        if flags[i]:
            for j in range(i*i, 258, i):
                flags[j] = 0
    return [i for i, flag in enumerate(flags) if flag]


PRIMES = small_primes()


def mod_power(base, exponent):
    value = 1
    while exponent:
        if exponent & 1:
            value = (value*base) % MODULUS
        base = (base*base) % MODULUS
        exponent >>= 1
    return value


def solution(index, seed, salt):
    lo = 1_000 + (index*104729 + salt) % 64_000
    flags = bytearray([1]) * WINDOW
    for prime in PRIMES:
        if prime*prime >= lo+WINDOW:
            break
        multiple = max(prime*prime, ((lo+prime-1)//prime)*prime) - lo
        if multiple < WINDOW:
            count = 1 + (WINDOW-1-multiple)//prime
            flags[multiple::prime] = bytes(count)
    state = (salt+index) % MODULUS
    previous = None
    for j, is_prime in enumerate(flags):
        if is_prime:
            prime = lo+j
            if previous is not None:
                gap = prime-previous
                state = (state + mod_power(prime+gap, 32769+2*gap)) % MODULUS
            previous = prime
    challenge = seed + index.to_bytes(8, "little") + state.to_bytes(8, "little")
    nonce = 0
    while True:
        proof = hashlib.sha256(challenge + nonce.to_bytes(8, "little")).digest()
        if proof[0] < 16:
            return int.from_bytes(proof[:8], "little")
        nonce += 1


def set_gate(gate):
    global start_gate
    start_gate = gate


def block(args):
    lo, hi, seed_hex, sync = args
    started = lab.begin()
    if sync:
        start_gate.wait(timeout=300)
    seed = bytes.fromhex(seed_hex)
    salt = int.from_bytes(seed[:8], "little")
    output = array("Q", (solution(i, seed, salt) for i in range(lo, hi)))
    worker = lab.finish(started)
    worker.update(items=hi-lo, first=lo, stop=hi)
    return output, worker


def run(p, size, mode, seed):
    args = [(i*size//p, (i+1)*size//p, seed, p > 1) for i in range(p)]
    if p == 1:
        parts = [block(args[0])]
    elif mode == "threads":
        with ThreadPoolExecutor(p, initializer=set_gate, initargs=(threading.Barrier(p),)) as pool:
            parts = list(pool.map(block, args))
    else:
        with ProcessPoolExecutor(p, mp_context=lab.CTX, initializer=set_gate,
                                 initargs=(lab.CTX.Barrier(p),)) as pool:
            parts = list(pool.map(block, args))
    values = array("Q")
    for output, _ in parts:
        values.extend(output)
    return lab.digest_values(values), [w for _, w in parts], {"prime_window": WINDOW}


if __name__ == "__main__":
    lab.run_phase(1, run)
