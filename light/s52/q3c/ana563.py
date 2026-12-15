"""(563) L16; based on (558) c(β): об'єднаний корелятор + джекніф (як r507/e1_507.py); r = E1/E1_free для k1 (τ3) і k2 (τ2), L12."""
import sys, glob, numpy as np
sys.path.insert(0, '/mnt/project-files/model/s52/r507'); from free507 import en, Cfree
L = int(sys.argv[1]) if len(sys.argv)>1 else 16
print("beta  <P>     k1: E1±   r1±        k2: E1±   r2±")
for b in (0.52, 0.55):
    fs = sorted(glob.glob(f"/mnt/project-files/model/s52/q3/runs_p/ph_L{L}_T{L}_b{b:.3f}_*cold.npz"))
    if len(fs) < 2: print(b, "мало файлів", len(fs)); continue
    D = [np.load(f) for f in fs]; Cb = np.array([d["C"].mean(0) for d in D]); P = np.mean([d["P"].mean() for d in D]) if "P" in D[0] else np.nan
    row = f"{b:.2f}  {P:.4f}  n{len(fs)}"
    for ki, tau in ((0, 3), (1, 2)):
        pool = en(Cb.mean(0)[..., ki], L, tau)
        jk = np.array([en(np.delete(Cb, i, 0).mean(0)[..., ki], L, tau)[:2] for i in range(len(Cb))]); n = len(Cb)
        s = np.sqrt((n-1)/n*((jk[:, 0]-jk[:, 0].mean())**2).sum())
        fr = en(Cfree(L, L, ki+1), L, tau)[0]
        row += f" | k{ki+1}: {pool[0]:.4f}±{s:.4f} r {pool[0]/fr:.4f}±{s/fr:.4f}"
    print(row)
