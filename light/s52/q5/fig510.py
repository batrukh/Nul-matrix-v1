"""(510) малюнок: (а) густина струмів монополів ρ_J(β), L8 (і L12), (б) розподіл довжин петель у фазі Кулона, (в) класична енергія пари монополів E(r)/β (L16)."""
import json, glob, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]; TX = "#191919"; T2 = "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": T2, "axes.labelcolor": TX, "xtick.color": T2, "ytick.color": T2})
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
def agg(L, st):
    D = {}
    for f in glob.glob(f"runs/kuhn_L{L}_T{L}_b*_{st}.json"):
        r = json.load(open(f)); D.setdefault(r["beta"], []).append(r["rho_J"])
    b = np.array(sorted(D)); return b, np.array([np.mean(D[x]) for x in b])
for (L, st, c, lab) in ((8, "hot", C[1], "L8, гарячий старт (конфайнмент)"), (8, "cold", C[0], "L8, холодний старт (фаза Кулона)"), (12, "cold", C[2], "L12, холодний старт")):
    b, y = agg(L, st)
    if len(b): ax[0].semilogy(b, y, "o-" if L == 8 else "s", color=c, lw=2, ms=6, label=lab)
ax[0].axvline(0.497, color=T2, ls=":", lw=1); ax[0].text(0.51, 3e-2, "β_c ≈ 0,497 (499)", color=T2, fontsize=9)
ax[0].set_xlabel("β = 1/g²"); ax[0].set_ylabel("густина струмів монополів ρ_J"); ax[0].set_title("(а) плазма → розріджений газ петель", fontsize=10, color=TX); ax[0].legend(fontsize=8, frameon=False)
for i, b in enumerate((0.52, 0.62, 0.80, 1.00)):
    H = np.zeros(4097)
    for f in glob.glob(f"runs/kuhn_L8_T8_b{b:.3f}_s*_cold.json"): H += np.array(json.load(open(f))["len_hist"])
    k = np.nonzero(H)[0]; ax[1].semilogy(k, H[k]/H.sum(), "o-", color=C[i], lw=2, ms=5, label=f"β {b:.2f}".replace(".", ","))
ax[1].set_xlim(3, 40); ax[1].set_xlabel("довжина замкненої петлі струму"); ax[1].set_ylabel("частка петель"); ax[1].set_title("(б) фаза Кулона: малі петлі (віртуальні пари)", fontsize=10, color=TX); ax[1].legend(fontsize=8, frameon=False)
R = np.load("derive510_L16_001.npy") if glob.glob("derive510_L16_001.npy") else None
if R is not None:
    s = R[:, 2] > 1; r = R[s, 0]; E = R[s, 2]; ax[2].plot(r, E, "o", color=C[0], ms=7, label="повна дія (cos), L16")
    X = np.c_[np.ones((r >= 3).sum()), -1/r[r >= 3]]; (a, c), *_ = np.linalg.lstsq(X, E[r >= 3], rcond=None)
    rr = np.linspace(1.5, 8, 100); ax[2].plot(rr, a - c/rr, color=C[1], lw=2, label=f"2M − C/r: M ≈ {a/2:.1f}β".replace(".", ","))
ax[2].text(3.2, 33.4, "r = 1: пара анігілює", color=T2, fontsize=8); ax[2].set_xlabel("відстань r (кроки нитки 001)"); ax[2].set_ylabel("E(r)/β"); ax[2].set_title("(в) класична пара монополь–антимонополь", fontsize=10, color=TX); ax[2].legend(fontsize=8, frameon=False)
for a_ in ax: a_.spines[["top", "right"]].set_visible(False); a_.grid(alpha=0.25, lw=0.5)
plt.tight_layout(); plt.savefig("/mnt/project-files/figures/fig510_monopole_matter.png", dpi=150)
