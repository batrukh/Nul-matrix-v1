"""(564б) фотон при r: pooled GEVP + jackknife як ana563; r_E = E1/E1_free(r), E2/E1 vs вільне."""
import sys, glob, numpy as np
sys.path.insert(0, '/mnt/project-files/model/s52/q3d'); from free564 import Cfree, en
O = "/mnt/project-files/model/s52/q3d/runs"; L = 12; r = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
for b in (1.0, 0.6):
    fs = sorted(glob.glob(f"{O}/ph_L{L}_T{L}_b{b:.4f}_r{r:.2f}_s*_cold.npz"))
    if len(fs) < 2: print(b, "мало файлів", len(fs)); continue
    D = [np.load(f) for f in fs]; Cb = np.array([d["C"].mean(0) for d in D]); P = np.mean([d["P"].mean() for d in D]); n = len(Cb)
    row = f"β{b} r{r} <P>{P:.4f} n{n}"
    for ki, tau in ((0, 3), (1, 2)):
        pool = en(Cb.mean(0)[..., ki], L, tau); jk = np.array([en(np.delete(Cb, i, 0).mean(0)[..., ki], L, tau)[:2] for i in range(n)])
        s1 = np.sqrt((n-1)/n*((jk[:, 0]-jk[:, 0].mean())**2).sum()); q = jk[:, 1]/jk[:, 0]; s2 = np.sqrt((n-1)/n*((q-q.mean())**2).sum())
        fe = en(Cfree(L, L, ki+1, r), L, tau)
        row += f" | k{ki+1}: rE {pool[0]/fe[0]:.4f}±{s1/fe[0]:.4f} E2/E1 {pool[1]/pool[0]:.4f}±{s2:.4f} (free {fe[1]/fe[0]:.4f})"
    print(row)
