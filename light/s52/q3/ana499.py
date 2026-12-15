"""Аналіз (499): за (L, β, старт) — середнє ⟨P⟩ за зернами ± похибка, χ, петлі Вільсона, кройц χ(2,2), χ(3,3)."""
import json, glob, numpy as np, sys
D = sys.argv[1] if len(sys.argv) > 1 else "/mnt/project-files/model/s52/q3/runs"
R = {}
for f in glob.glob(D + "/kuhn_*.json"):
    d = json.load(open(f)); R.setdefault((d["L"], d["beta"], d["start"]), []).append(d)
def cr(W, r, s):
    W = np.array(W)
    with np.errstate(all="ignore"): return -np.log(W[r-1, s-1]*W[r-2, s-2]/(W[r-1, s-2]*W[r-2, s-1]))
print("L  β     старт n  ⟨P⟩±σ            χ      W11    W22    W33     кройц22  кройц33")
for k in sorted(R):
    v = R[k]; P = np.array([d["P"] for d in v]); chi = np.array([d["chi"] for d in v]); W = np.mean([d["W"] for d in v], 0)
    print(f"{k[0]}  {k[1]:.2f}  {k[2]:4s}  {len(v)}  {P.mean():.4f}±{P.std(ddof=1)/np.sqrt(len(P)) if len(P)>1 else 0:.4f}  {chi.mean():6.2f}  "
          f"{W[0,0]:.3f}  {W[1,1]:.4f} {W[2,2]:.5f}  {cr(W,2,2):7.3f}  {cr(W,3,3):7.3f}  розкид P {P.min():.3f}–{P.max():.3f}")
