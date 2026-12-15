import sys, glob, numpy as np
sys.path.insert(0,'.'); from free507 import en, Cfree
for L in (8,10,12):
  for b in (0.6,1.0):
    fs=sorted(glob.glob(f"/mnt/project-files/model/s52/q3/runs_p/ph_L{L}_T{L}_b{b:.3f}_*cold.npz"))
    Cb=np.array([np.load(f)["C"].mean(0) for f in fs])
    for ki,tau in ((0,3),(1,2)):
        per=np.array([en(c[...,ki],L,tau)[:2] for c in Cb]); pool=en(Cb.mean(0)[...,ki],L,tau)
        jk=np.array([en(np.delete(Cb,i,0).mean(0)[...,ki],L,tau)[:2] for i in range(len(Cb))])
        n=len(Cb); s=np.sqrt((n-1)/n*((jk-jk.mean(0))**2).sum(0))
        r=jk[:,1]/jk[:,0]; sr=np.sqrt((n-1)/n*((r-r.mean())**2).sum())
        fr=en(Cfree(L,L,ki+1),L,tau)
        print(f"L{L} b{b} k{ki+1}: per-seed E1 {np.nanmean(per[:,0]):.3f} E2/E1 {np.nanmean(per[:,1]/per[:,0]):.3f} | pooled E1 {pool[0]:.3f}±{s[0]:.3f} E2/E1 {pool[1]/pool[0]:.3f}±{sr:.3f} | free E1 {fr[0]:.3f} E2/E1 {fr[1]/fr[0]:.3f}")
