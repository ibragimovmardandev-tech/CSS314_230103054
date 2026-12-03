"""Run the experiments in order, committing each completed set of raw trials."""
import argparse
import fcntl
import getpass
import os
import shutil
import subprocess
import sys
from pathlib import Path

import bench

TASKS = ["task1_mc.py","task2_membw.py","task3_serial_dom.py","task4_nbody_weak.py"]
SOURCES = TASKS+["bench.py","verify_gustafson.py","run_lab.py","README.md",".gitignore"]


def call(*args):
    subprocess.run(args,check=True)


def tracked(name):
    return subprocess.run(["git","cat-file","-e",f"HEAD:{name}"],
                          stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0


def commit_file(filename,message):
    call("git","add","--",filename)
    call("git","commit","--only","-m",message,"--",filename)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    os.chdir(bench.ROOT)
    if not shutil.which("git") or not shutil.which("bash"):
        sys.exit("Install Git and Bash before starting.")
    if not Path(".git").exists():
        call("git","init","-b","main")
    with Path(".git/gustafson-run.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Another run is already active in this repository.")
        for field,default in [("name",getpass.getuser()),
                              ("email",f"{getpass.getuser()}@{os.uname().nodename}")]:
            result=subprocess.run(["git","config","--get",f"user.{field}"],capture_output=True)
            if not result.stdout.strip():
                call("git","config","--local",f"user.{field}",default)
        if not tracked("run_lab.py"):
            call("git","add","--",*SOURCES)
            call("git","commit","--only","-m","Initialize Gustafson weak-scaling experiments",
                 "--",*SOURCES)
        for task,script in enumerate(TASKS,1):
            name=f"logs/task{task}.jsonl"
            if tracked(name):
                call("git","diff","--exit-code","HEAD","--",name)
                continue
            call(sys.executable,"-u",script)
            # Avoid committing an incomplete or inconsistent task after a restart.
            from verify_gustafson import audit
            audit(task,bench.load_rows(Path(name)))
            commit_file(name,f"Record task {task} measured trials")
        # pipefail propagates a failing verifier even when tee succeeds.
        call("bash","-o","pipefail","-c",'python3 verify_gustafson.py | tee RESULTS.txt')
        if not tracked("RESULTS.txt"):
            commit_file("RESULTS.txt","Verify scaling metrics, runtime and N-body digests")
        else:
            call("git","diff","--exit-code","HEAD","--","RESULTS.txt")
        print("Verified results and chronological commits are ready.",flush=True)


if __name__=="__main__":
    main()
