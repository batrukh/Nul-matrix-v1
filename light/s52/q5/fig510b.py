"""(510Б) малюнок: ⟨P⟩ і густина монополів усередині/в оболонці/зовні кулі від радіуса R (холодний старт), з об'ємними еталонами."""
import json, glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C = ["#257de0", "#f47230", "#00b894"]; T2 = "#666666"
D = {}
for f in glob.glob("runs_b/wound_L12_*bo0.70_R[1-9]*_cold.json"):
    r = json.load(open(f)); D.setdefault(r["R"], []).append(r)
R = np.array(sorted(D)); lab = ["усередині кулі", "оболонка", "зовні"]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for i in range(3):
    P = [np.mean([r["Ps"][i] for r in D[x]]) for x in R]; s = np.array(P) > 0
    ax[0].plot(R[s], np.array(P)[s], "o-", color=C[i], lw=2, ms=7, label=lab[i])
    rho = [np.mean([r["rho_tet"][i] for r in D[x]]) for x in R]; s = np.array(rho) > 0
    ax[1].semilogy(R[s], np.array(rho)[s], "o-", color=C[i], lw=2, ms=7, label=lab[i])
for a, (v1, v2) in zip(ax, ((0.207, 0.770), (0.234, 8.8e-5))):
    a.axhline(v1, color=T2, ls=":", lw=1); a.axhline(v2, color=T2, ls="--", lw=1)
ax[0].text(2.7, 0.26, "об'єм, конфайнмент (β 0,40)", color=T2, fontsize=8); ax[0].text(2.7, 0.735, "об'єм, фаза Кулона (β 0,70)", color=T2, fontsize=8)
ax[0].set_ylabel("⟨cos⟩ петель (порядок поля)"); ax[1].set_ylabel("густина монополів на тетраедр")
ax[0].set_title("(а) усередині кулі світло гасне", fontsize=10); ax[1].set_title("(б) монополі зібрані в кулі (×2000)", fontsize=10)
for a in ax:
    a.set_xlabel("радіус кулі з β < β_c, кроки ґратки"); a.spines[["top", "right"]].set_visible(False); a.grid(alpha=0.25, lw=0.5); a.legend(fontsize=8, frameon=False)
plt.tight_layout(); plt.savefig("/mnt/project-files/figures/fig510b_quantum_wound.png", dpi=150)
