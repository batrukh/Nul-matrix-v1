"""(510Б) аналіз: Р1–Р4 критерію criterion510b.txt."""
import json, glob, numpy as np
D = {}
for f in glob.glob("/mnt/project-files/model/s52/q5/runs_b/*.json"):
    r = json.load(open(f)); D.setdefault((r["L"], r["b_in"], r["b_out"], r["R"], r["start"]), []).append(r)
ms = lambda v: (np.nanmean(v), np.nanstd(v, ddof=1)/np.sqrt(len(v)) if len(v) > 1 else 0)
ref = {}
for k, R in sorted(D.items()):
    if k[3] == 0:
        P = ms([r["Ps"][2] for r in R]); rho = ms([r["rho_tet"][2] for r in R]); W = np.mean([r["W_out"] for r in R], 0)
        ref[(k[2], k[4])] = (P[0], rho[0], W)
        print(f"еталон L{k[0]} β {k[2]:.2f} {k[4]:4s} N{len(R)}: ⟨P⟩ {P[0]:.4f}±{P[1]:.4f}  ρ_tet {rho[0]:.3e}  W12/W11 {W[0,1]/W[0,0]:.3f}")
Pc = ref.get((0.4, "hot"), (np.nan,))[0]; Pk = ref.get((0.4, "cold"), (np.nan,))[0]; rho70 = ref.get((0.7, "cold"), (np.nan, np.nan))[1]
print(f"\nоб'ємні: конфайнмент β0,40 ⟨P⟩ {Pc:.4f}; метастаб. Кулон β0,40 {Pk:.4f}; ρ_tet(β0,70) {rho70:.3e}\n")
print("R    старт N  ⟨P⟩ in/shell/out           ρ_tet in / shell / out           in/out   W_in12/11  W_out12/11  Р1 Р2 Р3")
for k, R in sorted(D.items()):
    if k[3] == 0: continue
    P = [ms([r["Ps"][i] for r in R])[0] for i in range(3)]; rho = [ms([r["rho_tet"][i] for r in R])[0] for i in range(3)]
    Wi = np.mean([r["W_in"] for r in R], 0); Wo = np.mean([r["W_out"] for r in R], 0)
    wi = Wi[0, 1]/Wi[0, 0] if Wi[0, 0] != 0 else np.nan; wo = Wo[0, 1]/Wo[0, 0]
    r1 = abs(P[0] - Pc) < abs(P[0] - Pk) if P[0] > 0 else None
    r2 = rho[0] >= 10*rho[2] and abs(rho[2]/rho70 - 1) < 0.3 if rho[0] > 0 else None
    r3 = (wi < 0.3 and wo > 0.7) if not np.isnan(wi) else None
    print(f"{k[3]:<4} {k[4]:5s} {len(R)}  {P[0]:.3f} / {P[1]:.3f} / {P[2]:.3f}   {rho[0]:.3e} / {rho[1]:.3e} / {rho[2]:.3e}  {rho[0]/rho[2] if rho[2] else np.nan:8.0f}  {wi:9.3f}  {wo:9.3f}   {r1} {r2} {r3}")
