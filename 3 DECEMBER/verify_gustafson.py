"""Audit raw observations and the commit that introduced each completed log."""
import json
import math
import re
import subprocess
import sys
import bench


def check(condition,message):
    if not condition:
        raise ValueError(message)


def near(a,b):
    return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-12)


def git(*args):
    return subprocess.check_output(["git",*args],cwd=bench.ROOT)


def audit(task,rows):
    expected = bench.extended_grid(task,len(rows))
    check([(r["p"],r["mode"],r["trial"]) for r in rows]==expected,"Trial grid or order")
    base = rows[0]["base"]
    first = rows[0]
    cal = first["calibration"]
    check(cal and cal[-1]==dict(base=base,tp_ns=first["tp_ns"]),"Calibration record")
    target = bench.TARGET[task]
    tol = 15 if task==1 else target*0.075
    check(abs(first["tp_ns"]/1e9-target)<=tol,"Single-worker calibration range")
    refs,hashes = {},{}
    for r in rows:
        p,mode = r["p"],r["mode"]
        check(r["task"]==task and r["base"]==base and base>0,"Task or workload")
        size = round(math.sqrt(p)*base) if task==4 else p*base
        check(r["input_size"]==size,"Scaled input")
        ratio = size*(size-1)/(base*(base-1)) if task==4 else p
        check(near(r["work_ratio"],ratio),"Work ratio")
        if task==4:
            check(r["steps"]==25 and r["particles"]==size and
                  r["pair_evaluations"]==25*size*(size-1),"Pair interactions")
        if task==2:
            check(r["sweeps"]==40 and r["buffer_bytes_per_worker"]==8*base,"Memory workload")
        if task==1:
            check(0<r["integral_estimate"]<=1,"Path-integral estimate")
        if task==3:
            check(0<=r["unique_records"]<=size and r["cross_worker_pairs"]>=0 and
                  r["within_worker_pairs"]>=0,"Aggregation counters")
        ns = r["tp_ns"]
        phases = [r[k] for k in ("setup_ns","parallel_ns","reduce_ns")]
        check(all(v>0 for v in phases) and sum(phases)==ns,"Phase timings")
        check(r["epoch_end_ns"]-r["epoch_start_ns"]>=ns,"Elapsed clock interval")
        check(len(r["workers"])==p and len(set(r["worker_pids"]))==p and
              sorted(w["pid"] for w in r["workers"])==r["worker_pids"] and
              r["parent"]["pid"] not in r["worker_pids"],"Worker identity")
        for proc in [r["parent"],*r["workers"]]:
            check(proc["pid"]>0 and proc["ru_maxrss"]>0 and
                  all(proc[k]>=0 for k in ("user_s","system_s","ru_nvcsw","ru_nivcsw")),
                  "Resource telemetry")
        if p==r["trial"]==1:
            refs[mode]=ns
        alpha=(phases[0]+phases[2])/ns
        check(r["baseline_ns"]==refs[mode] and near(r["alpha"],alpha) and
              near(r["eweak"],refs[mode]/ns) and near(r["sscaled"],p-alpha*(p-1)),
              "Derived scaling metrics")
        check(re.fullmatch("[0-9a-f]{64}",r["sha256"]),"Invalid SHA-256")
        check(hashes.setdefault(p,r["sha256"])==r["sha256"],"Different final-state hashes")
    return sum(r["tp_ns"] for r in rows)


def main():
    total=0
    all_rows=[]
    prev_commit=None
    first_commit=git("rev-list","--max-parents=0","HEAD").decode().splitlines()[0]
    first_stamp=int(git("show","-s","--format=%ct",first_commit))
    for task in range(1,5):
        filename=f"logs/task{task}.jsonl"
        data=(bench.ROOT/filename).read_bytes()
        rows=[json.loads(s) for s in data.splitlines()]
        total+=audit(task,rows)
        all_rows.extend(rows)
        commits=git("log","--diff-filter=A","--format=%H","--",filename).decode().splitlines()
        check(len(commits)==1,f"Task {task}: missing or ambiguous log commit")
        commit=commits[0]
        check(git("show",f"{commit}:{filename}")==data,f"Task {task}: log changed after commit")
        stamp=int(git("show","-s","--format=%ct",commit))
        check(stamp >= rows[-1]["epoch_end_ns"]//10**9 and
              rows[0]["epoch_start_ns"]//10**9 >= (prev_commit or first_stamp),
              "Commit timestamps do not bracket the experiment")
        check(commit!=first_commit and (task==1 or commit!=old_hash),"Each task needs its own commit")
        if task>1:
            git("merge-base","--is-ancestor",old_hash,commit)
        prev_commit,old_hash=stamp,commit
    check(len({(r["host"],r["login"]) for r in all_rows})==1,"Machine identity changed")
    check(all(a["epoch_end_ns"]<=b["epoch_start_ns"] for a,b in zip(all_rows,all_rows[1:])),
          "Trial intervals overlap")
    check(total>=5700*10**9,"Measured trial time under 5,700 seconds")
    check(prev_commit-first_stamp>=5700,"Git history spans less than 95 minutes")
    print("Task  Mode      p  Run  W(p)/W1     Tp(s)     alpha     Eweak   Sscaled")
    for r in all_rows:
        print(f"{r['task']:4}  {r['mode']:7} {r['p']:3} {r['trial']:4} {r['work_ratio']:8.4f}"
              f" {r['tp_ns']/1e9:9.3f} {r['alpha']:9.5f} {r['eweak']:9.4f} {r['sscaled']:9.4f}")
    print(f"\nVerified {len(all_rows)} trials, {total/1e9:.2f} measured seconds "
          f"({total/6e10:.2f} minutes). All four N-body hash pairs match.")
    print("Eweak uses the first single-worker trial for each task and exchange mode.")
    print("Endpoint comparisons (p=1 -> p=8; arithmetic means over trials):")
    for task,mode in [(1,"default"),(2,"default"),(3,"default"),(4,"ipc"),(4,"shm")]:
        groups=[[r for r in all_rows if (r["task"],r["mode"],r["p"])==(task,mode,p)]
                for p in (1,8)]
        def means(field,scale=1):
            return [sum(r[field] for r in group)/len(group)/scale for group in groups]
        t1,t8=means("tp_ns",1e9)
        a1,a8=means("alpha")
        e8=means("eweak")[1]
        print(f"  Task {task} {mode}: time {t1:.2f} -> {t8:.2f} s; "
              f"alpha {a1:.5f} -> {a8:.5f}; Eweak(8) {e8:.4f}.")
        if task==2:
            b1,b8=means("logical_gb_s")
            print(f"    Aggregate logical RMW bandwidth: {b1:.3f} -> {b8:.3f} GB/s.")
        if task==3:
            x,y=means("reduce_ns",1e9)
            print(f"    Central reduction and teardown: {x:.3f} -> {y:.3f} s.")
    for p in bench.COUNTS:
        a,b=[next(r["tp_ns"] for r in all_rows if (r["task"],r["mode"],r["p"])==(4,m,p))
             for m in ("ipc","shm")]
        print(f"  N-body p={p}: IPC/SharedMemory elapsed time ratio {a/b:.3f}.")


if __name__=="__main__":
    try:
        main()
    except (OSError,ValueError,KeyError,TypeError,subprocess.CalledProcessError) as exc:
        sys.exit(f"Verification failed: {exc}")
