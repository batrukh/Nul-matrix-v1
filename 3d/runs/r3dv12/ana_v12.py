import ast, glob, json, os, numpy as np
R="/mnt/project-files/model/s52"
def parse(log):
    recs=[]
    for l in open(log):
        l=l.strip()
        if l.startswith("{'A2'"):
            try: recs.append(ast.literal_eval(l))
            except Exception: pass
    return recs
def one(d):
    log=d+"/log"; recs=parse(log)
    if not recs: return None
    tb=next((r['t'] for r in recs if r.get('big',0)>=50),None)
    last=recs[-1]; frac=last.get('big',0)/4096
    npz=glob.glob(d+"/*.npz"); npz=[x for x in npz if not x.endswith("_ck.npz")]
    drift=dead=None
    if npz:
        z=np.load(npz[0])["z"]; rho=np.abs(z)**2; drift=rho.sum()/(3.0*len(rho))-1; dead=(rho<0.05).mean()
    return dict(world=last.get('big',0)>=50, tb=tb, frac=frac, t=last['t'], drift=drift, dead=dead)
def wilson(k,n,z=1.96):
    if n==0: return (0,0)
    p=k/n; c=(p+z*z/2/n)/(1+z*z/n); h=z*np.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n); return (max(0,c-h),min(1,c+h))
arms={"base":[f"{R}/r491/V/dt0.005_s{s}_T100" for s in range(1,9)]}
for a in "A1 A2 A3 A4 B0 B1 B2 B3".split(): arms[a]=[f"runs/{a}_s{s}" for s in range(1,9)]
out={}
for a,ds in arms.items():
    rs=[one(d) for d in ds if os.path.exists(d+"/done")]; rs=[r for r in rs if r]
    if not rs: continue
    k=sum(r['world'] for r in rs); n=len(rs)
    tbs=[r['tb'] for r in rs if r['tb'] is not None]; fr=[r['frac'] for r in rs]
    dr=[r['drift'] for r in rs if r['drift'] is not None]; de=[r['dead'] for r in rs if r['dead'] is not None]
    out[a]=dict(n=n,world=k,wilson=wilson(k,n),tb_med=float(np.median(tbs)) if tbs else None,frac_med=float(np.median(fr)),
                drift_med=float(np.median(dr)) if dr else None, dead_med=float(np.median(de)) if de else None, tbs=tbs, fracs=[round(x,3) for x in fr])
    o=out[a]; print(f"{a:5s} {k}/{n} W[{o['wilson'][0]:.2f},{o['wilson'][1]:.2f}] tb {o['tb_med']} frac {o['frac_med']:.3f} drift {o['drift_med']} dead {o['dead_med']}  tbs {tbs}")
json.dump(out,open("result_v12.json","w"),indent=1)
