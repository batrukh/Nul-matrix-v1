"""Черга (498): кожен рядок jobs498.txt = Lx Ly hbar M seed wx; результат — рядок у res498.jsonl; resume — пропуск зроблених."""
import sys, json, os
from multiprocessing import Pool
import ed498 as E
def key(a): return "%d_%d_%g_%d_%d_%d" % tuple(a)
def work(a):
    r = E.run(*a); r["key"] = key(a)
    with open("res498.jsonl", "a") as f: f.write(json.dumps(r) + "\n")
    return key(a)
if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    done = set()
    if os.path.exists("res498.jsonl"):
        for l in open("res498.jsonl"): done.add(json.loads(l)["key"])
    jobs = []
    for l in open(sys.argv[1]):
        p = l.split()
        if not p: continue
        a = (int(p[0]), int(p[1]), float(p[2]), int(p[3]), int(p[4]), int(p[5]))
        if key(a) not in done: jobs.append(a)
    print("jobs", len(jobs), flush=True)
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as P:
        for k in P.imap_unordered(work, jobs): print("done", k, flush=True)
