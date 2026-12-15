"""(500) Малюнок: Z = e²_R/e²_0 проти β (з тадполом) і α_R(ħ) з лінією 1/137."""
import numpy as np, subprocess, re, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
out = subprocess.run(["python3", "/mnt/project-files/model/s52/q3e/ana500.py"], capture_output=True, text=True).stdout
R = []
for l in out.splitlines()[1:]:
    m = re.match(r"(\w+) L(\d+) β([\d.]+) n(\d+) \| (\S+) \| .*?\| ([\d.]+)±([\d.]+) \| ([\d.]+)±([\d.]+) .*1/Ps ([\d.]+)", l)
    if m: R.append((m[1], int(m[2]), float(m[3]), m[5], float(m[6]), float(m[7]), float(m[10])))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for L, d, mk, c in ((12, "(001)", "o", "C0"), (12, "(011)", "s", "C1"), (16, "(001)", "^", "C2"), (16, "(011)", "v", "C3")):
    S = [r for r in R if r[0] == "kuhn" and r[1] == L and r[3] == d]
    if S: ax[0].errorbar([r[2] for r in S], [r[4] for r in S], [r[5] for r in S], fmt=mk, color=c, label=f"Кун L{L}, напрямок {d}", ms=5, capsize=2)
S = sorted({r[2]: r[6] for r in R if r[0] == "kuhn" and r[1] == 12}.items())
ax[0].plot([s[0] for s in S], [s[1] for s in S], "k--", lw=1, label="тадпол 1/⟨cos θ_p⟩")
C = [r for r in R if r[0] == "cubic"]
if C: ax[0].errorbar([r[2] for r in C], [r[4] for r in C], [r[5] for r in C], fmt="D", color="C4", label="кубічна L12 (контроль)", ms=5)
ax[0].axvline(0.497, color="gray", lw=0.8); ax[0].text(0.505, 1.02, "β_c", color="gray")
ax[0].axhline(1, color="gray", lw=0.5); ax[0].set_xlabel("β = 1/g²"); ax[0].set_ylabel("e²_R / e²_0"); ax[0].set_title("Перенормування заряду"); ax[0].legend(fontsize=8)
K = [r for r in R if r[0] == "kuhn" and r[1] == 12 and r[3] == "(001)"]
h = np.array([4.64/r[2] for r in K]); a = np.array([r[4]*0.0224/r[2] for r in K]); e = np.array([r[5]*0.0224/r[2] for r in K])
ax[1].errorbar(h, a, e, fmt="o", color="C0", label="α_R, K 8,4 (ħ = 4,64/β)")
ax[1].errorbar(h*3.79/4.64, a, e, fmt="s", color="C1", mfc="none", label="α_R, K 5,6 (ħ = 3,79/β)")
hh = np.linspace(0.5, 9.5, 100); ax[1].plot(hh, 0.0224*hh/4.64, "C0:", lw=1, label="голе α_0, K 8,4")
ax[1].axhline(1/137.036, color="r", lw=1); ax[1].text(0.6, 0.0095, "1/137", color="r")
ax[1].axvline(9.34, color="C0", ls="--", lw=0.8); ax[1].axvline(7.63, color="C1", ls="--", lw=0.8); ax[1].text(7.7, 0.002, "ħ_c (ізотроп. дія)", fontsize=8)
ax[1].set_xlabel("ħ (ізотропна дія; у гамільт. межі ≈ на 17 % менше)"); ax[1].set_ylabel("α_R = e²_R / 4π"); ax[1].set_title("Стала тонкої структури моделі"); ax[1].legend(fontsize=8); ax[1].set_xlim(0, 10)
plt.tight_layout(); plt.savefig("/mnt/project-files/figures/fig500_charge_e2.png", dpi=130); print("ok")
