"""(500) Аналіз: Z(R,T) = β·χ_МК/χ_вільн (кройц), α_R = Z·A/β, похибки — складаний ніж за зернами."""
import numpy as np, glob, re, sys, collections
D = "/mnt/project-files/model/s52/q3e"; A = {"kuhn": 0.0224, "cubic": 0.0796}; KH = {"8,4": 4.64, "5,6": 3.79}
def chi_of_logW(lw):  # lw[R-1,T-1] = ln W; повертає χ[R,T] для R,T >= 2 (індекси 2..6)
    l = np.zeros((7, 7)); l[1:, 1:] = lw
    return -(l[2:, 2:] + l[1:-1, 1:-1] - l[2:, 1:-1] - l[1:-1, 2:])  # (5,5): R,T = 2..6
groups = collections.defaultdict(list); PP = collections.defaultdict(list)
for f in sorted(glob.glob(D + "/runs/*.npz")):
    m = re.search(r"(kuhn|cubic)_L(\d+)_T(\d+)_b([\d.]+)_s(\d+)", f); lat, L, Lt, b = m[1], int(m[2]), int(m[3]), float(m[4])
    d = np.load(f); groups[(lat, L, Lt, b)].append(d["Ws"].mean(0)); PP[(lat, L, Lt, b)].append(d["ser"].mean(0))
names = {"kuhn": ["(001)", "(011)"], "cubic": ["(001)"]}
print("lat L β n | тип | Z(3,3) Z(4,4) Z(5,5) Z(4,5) | Z план (R,T 3–5) | α_R | ħ(K8,4) ħ(K5,6) | W(6,6) | тадпол 1/⟨cos⟩")
for (lat, L, Lt, b), Ws in sorted(groups.items()):
    Ws = np.array(Ws); n = len(Ws); F = np.load(f"{D}/ref_{lat}_L{L}.npz")
    for ti, nm in enumerate(names[lat]):
        Fr = F["F_z"] if ti == 0 else F["F_d011"]; chiF = chi_of_logW(-Fr[1:, 1:])
        def Z(sub):
            w = sub[:, ti].mean(0); return b*chi_of_logW(np.log(w))/chiF
        z0 = Z(Ws); jk = np.array([Z(np.delete(Ws, i, 0)) for i in range(n)]) if n > 1 else np.array([z0])
        err = np.sqrt((n - 1)/n*((jk - jk.mean(0))**2).sum(0)) if n > 1 else np.zeros_like(z0)
        sel = [(1, 1), (2, 2), (3, 3), (2, 3), (3, 2), (1, 2), (2, 1), (1, 3), (3, 1)]  # R,T 3..5
        wgt = np.array([1/max(err[s], 1e-9)**2 for s in sel]); zp = (np.array([z0[s] for s in sel])*wgt).sum()/wgt.sum()
        zpj = np.array([(np.array([j[s] for s in sel])*wgt).sum()/wgt.sum() for j in jk]); ezp = np.sqrt((n - 1)/n*((zpj - zpj.mean())**2).sum()) if n > 1 else 0
        a = zp*A[lat]/b
        print(f"{lat} L{L} β{b:.2f} n{n} | {nm} | " + " ".join(f"{z0[s]:.3f}±{err[s]:.3f}" for s in [(1, 1), (2, 2), (3, 3), (2, 3)])
              + f" | {zp:.3f}±{ezp:.3f} | {a:.4f}±{ezp*A[lat]/b:.4f} | {KH['8,4']/b:.2f} {KH['5,6']/b:.2f} | {Ws[:, ti, 5, 5].mean():.4f} | 1/Ps {1/np.mean(PP[(lat, L, Lt, b)], 0)[0]:.3f} 1/Pt {1/np.mean(PP[(lat, L, Lt, b)], 0)[1]:.3f}")
