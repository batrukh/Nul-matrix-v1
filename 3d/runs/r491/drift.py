import glob, json, os, numpy as np, sys, re
R="/mnt/project-files/model/s52"
rows=[]
for js in glob.glob(R+"/r*/**/*.json", recursive=True):
    npz=js[:-5]+".npz"
    if not os.path.exists(npz): continue
    try:
        d=json.load(open(js))
        if "s0" not in d or "m" not in d: continue
        Z=np.load(npz, allow_pickle=True)
        if "z" not in Z.files: continue
        z=Z["z"]; m=d["m"]
        if z.shape[0]!=m: continue
        S=float((np.abs(z)**2).sum()); s0=float(d["s0"])
        rho=np.abs(z)**2
        big=d["w2"][-1].get("big") if d.get("w2") else None
        rows.append(dict(f=js.replace(R+"/",""), L=d.get("L"), s0=s0, drift=S/(s0*m)-1, dead=float((rho<0.05).mean()), big=big, n=d.get("L",0)**3))
    except Exception as e: pass
json.dump(rows, open("drift_all.json","w"))
import collections
g=collections.defaultdict(list)
for r in rows: g[r["f"].split("/")[0]].append(r)
for k in sorted(g):
    v=g[k]; dr=np.array([x["drift"] for x in v]); de=np.array([x["dead"] for x in v])
    print(f"{k:8s} n={len(v):3d} drift med {np.median(dr):+.2e} max|.| {np.abs(dr).max():.2e} dead med {np.median(de):.3f} max {de.max():.3f}")
