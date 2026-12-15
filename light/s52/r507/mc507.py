import sys, glob, numpy as np
sys.path.insert(0,'.'); from free507 import en, Cfree
import io, contextlib
rng=np.random.default_rng(0)
for L in (8,10,12):
  for b in (0.6,0.8,1.0):
    fs=sorted(glob.glob(f"/mnt/project-files/model/s52/q3/runs_p/ph_L{L}_T{L}_b{b:.3f}_*cold.npz"))
    if not fs: continue
    Cb=np.array([np.load(f)["C"] for f in fs])  # seeds × 10 blocks × Lt × 18 × 18 × 2
    for ki,tau in ((0,3),(1,2)):
        def ratio(C):
            e=en(C[...,ki],L,tau); return e[1]/e[0]
        # n_blocks total pooled: 1,2,4 (blocks), 10 (1 seed), 20, 40, 80 (all)
        Ns=[1,2,5,10,20,40,80]; flat=Cb[...,ki].reshape(-1,L,18,18)
        out=[]
        for N in Ns:
            rs=[]
            for rep in range(12):
                idx=rng.choice(len(flat),N,replace=False); C=flat[idx].mean(0)
                e=en(C,L,tau); rs.append(e[1]/e[0])
            rs=np.array(rs); out.append(f"{N}:{np.nanmean(rs):.3f}")
        Cf=Cfree(L,L,ki+1); ef=en(Cf,L,tau)
        print(f"L{L} b{b} k{ki+1} τ{tau}  E2/E1 vs pooled blocks  "+" ".join(out)+f"   | free {ef[1]/ef[0]:.3f}")
