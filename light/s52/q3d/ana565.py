"""(565) FSS-lite: β_c(L), стрибок ΔP(L) біля β_c, довгі ряди L6/L8: гістограма, тунелювання, τ_int у фазах."""
import glob, re, numpy as np, subprocess
O = "/mnt/project-files/model/s52/q3d/runs"
def tau_int(x, wmax=500):
    x = x - x.mean(); v = x.var(); t = 0.5
    for w in range(1, wmax):
        c = (x[:-w]*x[w:]).mean()/v; t += c
        if w >= 6*t: break
    return t
print("L  β     nK nC   P_K     P_C     ΔP")
for L in (6, 8, 10, 12):
    for b in (0.495, 0.5):
        fs = glob.glob(f"{O}/P_L{L}_T{L}_b{b:.4f}_r1.00_s[1-8]_mixed_P.npy")
        xs = [np.load(f)[-300:].mean() for f in fs]; K = [x for x in xs if x > 0.45]; C = [x for x in xs if x < 0.35]
        print(L, b, len(K), len(C), f"{np.mean(K) if K else np.nan:.4f} {np.mean(C) if C else np.nan:.4f}")
# стрибок при β_c: лінійна інтерполяція P_K(β) і P_C(β) до β=0,4975 з усіх β (метастабільні гілки)
for L in (6, 8, 10, 12):
    pk, pc = {}, {}
    for f in glob.glob(f"{O}/P_L{L}_T{L}_b*_r1.00_s[1-8]_mixed_P.npy"):
        b = float(re.search(r"_b([0-9.]+)_", f).group(1)); x = np.load(f)[-300:].mean()
        (pk if x > 0.45 else pc).setdefault(b, []).append(x)
    def at(d, b0=0.4975):
        bs = np.array(sorted(d)); ys = np.array([np.mean(d[b]) for b in bs])
        if len(bs) < 2: return np.nan
        i = np.argsort(abs(bs - b0))[:2]; p = np.polyfit(bs[i], ys[i], 1); return np.polyval(p, b0)
    print(f"L{L}: P_K(0.4975) {at(pk):.4f}  P_C(0.4975) {at(pc):.4f}  ΔP {at(pk)-at(pc):.4f}")
for L in (6, 8):
    for f in sorted(glob.glob(f"{O}/P_L{L}_T{L}_b0.4975_r1.00_s10[1-4]_mixed_P.npy")):
        x = np.load(f); ph = x > 0.44; flips = int((np.diff(ph.astype(int)) != 0).sum())
        h, e = np.histogram(x, 30, (0.2, 0.7))
        tK = tau_int(x[ph]) if ph.sum() > 2000 else np.nan; tC = tau_int(x[~ph]) if (~ph).sum() > 2000 else np.nan
        print(f"L{L} {f.split('_s')[1][:3]}: N {len(x)} частка K {ph.mean():.3f} переходів {flips} τ_int K {tK:.1f} C {tC:.1f}  hist {' '.join(map(str,h))}")
