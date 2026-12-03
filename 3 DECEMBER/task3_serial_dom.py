"""Truncated-digest collision candidates, local selection and a central merge sort."""
from collections import Counter
import hashlib
import operator
import struct
import bench

RECORD = struct.Struct(">IIQ")


def worker(worker_id,size):
    bench.gate.wait(timeout=600)
    selected = []
    prefix = worker_id.to_bytes(4,"big")
    for i in range(size):
        # Repeated SHA-256 inside PBKDF2 keeps candidate generation compute-bound.
        digest = hashlib.pbkdf2_hmac("sha256",i.to_bytes(8,"big"),prefix,96,dklen=16)
        if digest[3] < 8:
            key = int.from_bytes(digest[:2],"big")
            selected.append((key,worker_id,i))
    return selected,bench.stats(bench.initial)


def reduce_results(lists):
    # CPython's stable adaptive merge sort orders the combined records by key.
    merged = sorted({item for part in lists for item in part},key=operator.itemgetter(0,1,2))
    digest = hashlib.sha256()
    counts = Counter()
    previous_key = None
    total = cross_pairs = within_pairs = 0
    for key,source,i in merged:
        if key != previous_key:
            counts.clear()
            total = 0
            previous_key = key
        within_pairs += counts[source]
        cross_pairs += total-counts[source]
        counts[source] += 1
        total += 1
        digest.update(RECORD.pack(key,source,i))
    digest.update(f"{within_pairs}/{cross_pairs}".encode())
    return digest.hexdigest(),dict(unique_records=len(merged),cross_worker_pairs=cross_pairs,
                                    within_worker_pairs=within_pairs)


def run(p,size,mode):
    return bench.pooled(p,size,mode,worker,reduce_results)


if __name__ == "__main__":
    bench.main(3,run,40000)
