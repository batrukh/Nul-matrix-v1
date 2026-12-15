"""(510) контроль: електричний статичний потенціал на тому ж торі Куна (лапласіан графа ниток, вага 1), уздовж (001), та сама підгонка −A/r, що в derive510 — щоб відокремити ефект періодичних образів."""
import sys, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg
sys.path.insert(0, "/mnt/project-files/model/s52/q3"); from mc499 import kuhn
L = int(sys.argv[1]); DIR = np.array([int(x) for x in sys.argv[2]]) if len(sys.argv) > 2 else np.array([0, 0, 1]); n, tail, head, QV, xl = kuhn(L)
Lap = coo_matrix((np.r_[np.ones(len(tail)), np.ones(len(tail)), -np.ones(len(tail)), -np.ones(len(tail))],
                  (np.r_[tail, head, tail, head], np.r_[tail, head, head, tail])), shape=(n, n)).tocsr()
idx = lambda x, y, z: ((x % L)*L + y % L)*L + z % L
c0 = idx(2, 2, 2); b = -np.ones(n)/n; b[c0] += 1
G = cg(Lap, b, rtol=1e-12, maxiter=20000)[0]; G -= G.mean()
r = np.arange(1, L//2 + 1); V = np.array([G[c0] - G[idx(*(np.array([2, 2, 2]) + k*DIR))] for k in r])  # V/g² = G(0) − G(r) (енергія пари = g²·(G0−Gr))
for rmin in (2, 3):
    s = r >= rmin; X = np.c_[np.ones(s.sum()), -1/r[s]]; (c, A), *_ = np.linalg.lstsq(X, V[s], rcond=None)
    print(f"L{L} electric fit r>={rmin}: A_fit = {A:.5f}  (A_inf з (500) = 0,0224)")
