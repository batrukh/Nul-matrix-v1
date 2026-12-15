"""Аналіз (499) анізотропія ξ і змішаний старт: середні ⟨Ps⟩, ⟨Pt⟩ за зернами для (ξ, L, Lt, β, старт)."""
import json, glob, numpy as np
R = {}
for f in glob.glob("/mnt/project-files/model/s52/q3/runs_x/*.json"):
    d = json.load(open(f)); R.setdefault((d["xi"], d["L"], d["Lt"], d["beta"], d["start"]), []).append(d)
print("ξ  L Lt  β     старт n  ⟨Ps⟩  ⟨Pt⟩  (min–max Ps)")
for k in sorted(R):
    v = R[k]; Ps = np.array([d["Ps"] for d in v]); Pt = np.array([d["Pt"] for d in v])
    print(f"{k[0]:.0f}  {k[1]} {k[2]:2d}  {k[3]:.3f} {k[4]:5s} {len(v)}  {Ps.mean():.4f} {Pt.mean():.4f}  ({Ps.min():.3f}–{Ps.max():.3f})")
