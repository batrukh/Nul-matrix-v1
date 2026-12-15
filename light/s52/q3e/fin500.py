"""(500) Підсумок: α_R(ħ), екстраполяція до 1/137 і до β_c; Z проти тадпола 1/⟨cos⟩."""
import numpy as np, subprocess, re
out = subprocess.run(["python3", "/mnt/project-files/model/s52/q3e/ana500.py"], capture_output=True, text=True).stdout
rows = []
for l in out.splitlines()[1:]:
    m = re.match(r"(\w+) L(\d+) β([\d.]+) n(\d+) \| (\S+) \| .*?\| ([\d.]+)±([\d.]+) \| ([\d.]+)±([\d.]+) .*1/Ps ([\d.]+) 1/Pt ([\d.]+)", l)
    if m: rows.append((m[1], int(m[2]), float(m[3]), m[5], float(m[6]), float(m[7]), float(m[10]), float(m[11])))
K = [r for r in rows if r[0] == "kuhn" and r[1] == 12]
bs = sorted(set(r[2] for r in K)); Z = np.array([np.mean([r[4] for r in K if r[2] == b]) for b in bs]); tad = np.array([[r[6] for r in K if r[2] == b][0] for b in bs]); bs = np.array(bs)
print("β  Z(сер. 2 напр.)  тадпол  надлишок%  α_R  ħ(K8,4) ħ(K5,6)")
for b, z, t in zip(bs, Z, tad): print(f"{b:.2f} {z:.3f} {t:.3f} {100*(z/t-1):+.1f} {z*0.0224/b:.4f} {4.64/b:.2f} {3.79/b:.2f}")
hi = bs >= 1.0; c = np.polyfit(1/bs[hi], Z[hi] - 1, 1)  # Z−1 ≈ c1/β + c0
f = lambda b: (1 + np.polyval(c, 1/b))*0.0224/b
from scipy.optimize import brentq
bstar = brentq(lambda b: f(b) - 1/137.036, 2, 10)
print(f"Z−1 ≈ {c[0]:.3f}/β + {c[1]:+.3f} (β ≥ 1); α_R = 1/137 при β* = {bstar:.2f} → ħ* = {4.64/bstar:.2f} (K8,4) / {3.79/bstar:.2f} (K5,6), ізотроп. дія")
lo = bs <= 0.6; cl = np.polyfit(bs[lo], Z[lo]*0.0224/bs[lo], 1); print(f"α_R при β_c 0,497 (лін. екстрапол. з β 0,52–0,6): {np.polyval(cl, 0.497):.4f}")
