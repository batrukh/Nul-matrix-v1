"""(564а)/(565а) частка Кулона з mixed-стартів: фаза зерна за ⟨P⟩ останніх 300 розгорток (>0,45 К, <0,35 конф., інакше співіснування)."""
import sys, glob, json, re, numpy as np
O = "/mnt/project-files/model/s52/q3d/runs"
L = int(sys.argv[1]) if len(sys.argv) > 1 else 6
rs = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1.0, 1.25, 1.5]
for r in rs:
    rows = {}
    for f in glob.glob(f"{O}/P_L{L}_T{L}_b*_r{r:.2f}_s*_mixed_P.npy"):
        b = float(re.search(r"_b([0-9.]+)_", f).group(1)); P = np.load(f); x = P[-300:].mean()
        ph = "K" if x > 0.45 else ("C" if x < 0.35 else "M"); rows.setdefault(b, []).append((ph, x))
    out = []; fr = []
    for b in sorted(rows):
        v = rows[b]; nK = sum(p == "K" for p, _ in v); nC = sum(p == "C" for p, _ in v); nM = len(v) - nK - nC
        PK = np.mean([x for p, x in v if p == "K"]) if nK else np.nan; PC = np.mean([x for p, x in v if p == "C"]) if nC else np.nan
        out.append(f"  β{b:.3f}: K{nK} C{nC} M{nM} /{len(v)}  P_K {PK:.4f} P_C {PC:.4f}"); fr.append((b, (nK + 0.5*nM)/len(v)))
    bc = np.nan
    for (b1, f1), (b2, f2) in zip(fr, fr[1:]):
        if f1 < 0.5 <= f2: bc = b1 + (0.5 - f1)*(b2 - b1)/(f2 - f1); break
    print(f"L{L} r{r}: β_c(50%) = {bc:.4f}"); print("\n".join(out))
