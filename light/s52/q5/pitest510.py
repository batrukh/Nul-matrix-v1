"""(510Б) перевірка: чи гарячий старт при β 0,70 застрягає в секторі «π-потоку на трикутниках» (дія по 4-петлях = сума двох трикутників не бачить π на кожному)."""
import sys, numpy as np
sys.path.insert(0, "/mnt/project-files/model/s52/q3"); sys.path.insert(0, "/mnt/project-files/model/s52/q5")
from mc499 import build, sweep, plaq, nb_seed
from mono510 import geometry, currents
L, Lt, beta, start, ns = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], int(sys.argv[5])
g = build("kuhn", L, Lt); G = geometry(L, Lt, g); np.random.seed(1); nb_seed(1)
th = np.zeros(g["NL"]) if start == "cold" else np.random.uniform(-np.pi, np.pi, g["NL"]); d = 1.0
for i in range(ns):
    a = sweep(th, beta, g["PL"], g["PS"], g["ptr"], g["cp"], g["cj"], 2, 1, d)
    if i % 20 == 0: d = min(np.pi, d*(1.1 if a > 0.5 else 0.9))
m = g["m"]; S = th[:Lt*m].reshape(Lt, m)
ft = (S[:, G["TE"]]*G["TSn"]).sum(2); ft = (ft + np.pi) % (2*np.pi) - np.pi
print(start, "⟨P⟩", np.round(plaq(th, g["PL"], g["PS"], g["typ"]), 3), " |потік трикутника|: частка < π/4", round((np.abs(ft) < np.pi/4).mean(), 3), " > 3π/4", round((np.abs(ft) > 3*np.pi/4).mean(), 3))
mt, mp, v = currents(th, g, G, Lt); print("  ρ_tet", round(np.abs(mt).mean(), 4))
