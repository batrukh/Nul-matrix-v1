"""(510) аналіз: таблиця за β (середнє ± похибка по зернах), К1–К4 критерію criterion510.txt."""
import json, glob, sys, numpy as np
from scipy.stats import spearmanr
D = {}
for f in glob.glob("/mnt/project-files/model/s52/q5/runs/*.json"):
    r = json.load(open(f)); D.setdefault((r["L"], r["beta"], r["start"]), []).append(r)
ms = lambda v: (np.mean(v), np.std(v, ddof=1)/np.sqrt(len(v)) if len(v) > 1 else 0)
print("L  β     start  N  Ps            ρ_tet            ρ_J              big/Σ    big      кластери  обм.≠0   viol")
T = {}
for k in sorted(D):
    R = D[k]; L, b, st = k
    tot = [r["rho_J"]*(r["Lt"]*(r["nT"] + r["nS"])) for r in R]  # Σ|m| на конфігурацію
    frac = [r["big"]/t if t > 0 else 0 for r, t in zip(R, tot)]
    v = {q: ms([r[q] for r in R]) for q in ("Ps", "rho_tet", "rho_J", "big", "ncl", "nwind")}
    T[k] = v; viol = sum(r["viol"] for r in R)
    print(f"{L:<2} {b:.2f}  {st:<5} {len(R)}  {v['Ps'][0]:.4f}±{v['Ps'][1]:.4f}  {v['rho_tet'][0]:.3e}±{v['rho_tet'][1]:.1e}  {v['rho_J'][0]:.3e}±{v['rho_J'][1]:.1e}  {np.mean(frac):.3f}  {v['big'][0]:8.1f}  {v['ncl'][0]:8.2f}  {v['nwind'][0]:.3f}  {viol}")
for L in sorted({k[0] for k in D}):
    C = sorted((k[1], T[k]) for k in T if k[0] == L and k[2] == "cold" and k[1] >= 0.52 and T[k]["rho_J"][0] > 0)
    if len(C) >= 3:
        b = np.array([c[0] for c in C]); y = np.log([c[1]["rho_J"][0] for c in C])
        for lo, hi in ((0.52, 0.71), (0.55, 1.01), (0.52, 1.01)):
            s = (b >= lo) & (b <= hi)
            if s.sum() >= 3:
                p = np.polyfit(b[s], y[s], 1); res = y[s] - np.polyval(p, b[s]); R2 = 1 - res.var()/y[s].var()
                print(f"К1 L{L} β {lo}–{hi}: ln ρ_J = {p[1]:.2f} − {-p[0]:.2f}·β   R² = {R2:.4f}  (точок {s.sum()})")
# К4: (500) Z і тадпол
Z500 = {0.52: (1.708, 1.547), 0.55: (1.580, 1.472), 0.60: (1.454, 1.392), 0.70: (1.325, 1.299), 0.80: (1.262, 1.244), 1.00: (1.185, 1.179)}
x, y = [], []
for k in T:
    if k[0] == 8 and k[2] == "cold" and round(k[1], 2) in Z500:
        z, t = Z500[round(k[1], 2)]; x.append(T[k]["rho_J"][0]); y.append(z/t - 1)
if len(x) >= 3:
    rs = spearmanr(x, y); print(f"К4: надлишок Z/тадпол−1 vs ρ_J (L8): Спірмен {rs.correlation:.3f} (p {rs.pvalue:.3f}), точок {len(x)}")
    for a, c in sorted(zip(x, y)): print(f"   ρ_J {a:.3e}  надлишок {c:+.3f}")
