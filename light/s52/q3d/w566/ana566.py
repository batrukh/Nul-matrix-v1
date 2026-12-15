import glob, json, numpy as np
O="/mnt/project-files/model/s52/q3d/w566/runs"
for tag in ("diag_hb3.900_T6_cold","diag_hb3.900_T6_hot","diag_hb2.460_T6_cold","uni_hb9.600_T6_cold"):
    R=[json.load(open(f)) for f in sorted(glob.glob(f"{O}/w_s*_{tag}.json"))]
    P=np.array([r["P"] for r in R]); B=np.array([[x if x is not None else np.nan for x in r["beta_med"]] for r in R]); N=np.array([r["nloops"] for r in R])
    print(f"{tag} n{len(R)}")
    for k,nm in enumerate(("світ","Матриця","рана","інше")):
        print(f"  {nm:8s} ⟨P⟩ {P[:,k].mean():.3f} [{P[:,k].min():.3f}–{P[:,k].max():.3f}]  β мед {np.nanmean(B[:,k]):.3f}  частка петель {N[:,k].sum()/N.sum():.3f}")
    print("  С1 (світ≥0,60 & Матриця≤0,35):",int(((P[:,0]>=0.6)&(P[:,1]<=0.35)).sum()),"/",len(R),
          " С2 (Матриця≥0,60 & рана≤0,20):",int(((P[:,1]>=0.6)&(P[:,2]<=0.2)).sum()),"/",len(R))
