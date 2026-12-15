"""(510) крок 0: класичний статичний монополь квантових ниток на Куні (один шар часу).
Енергія поля на розгортку часу (ізотропна дія, лат. од.): E = β Σ_quads (1 − cos B_q),  B_q = (curl A)_q + 2π·(дираківська струна).
Пара монополь–антимонополь на відстані r уздовж осі (001) (як петлі Вільсона (500), тип 0), L³ періодично.
1) Гаусове наближення E ≈ (β/2) Σ B² — найменші квадрати (lsqr) → E(r) = 2M − C/r: маса M/β і магнітний коефіцієнт C/β.
2) Повна дія з cos — релаксація від гаусового розв'язку (L-BFGS) → поправка до M.
3) Дірак: електричний коефіцієнт A (500) = 0,0224 (V_e = −A g²/r уздовж (001)); перевірка A·C/β ↔ 1/4.
Виклик: python derive510.py L
"""
import sys, itertools, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from scipy.optimize import minimize
from collections import deque
sys.path.insert(0, "/mnt/project-files/model/s52/q3")
from mc499 import kuhn

L = int(sys.argv[1]) if len(sys.argv) > 1 else 16
DIR = np.array([int(x) for x in sys.argv[2]]) if len(sys.argv) > 2 else np.array([0, 0, 1])  # напрямок пари, напр. 001 або 111
n, tail, head, QV, xl = kuhn(L); m = len(tail)
I = np.array(list(itertools.product(range(L), repeat=3)))
idx = lambda c: ((c[..., 0] % L)*L + (c[..., 1] % L))*L + (c[..., 2] % L)
key = {}
for e in range(m): key[(tail[e], head[e])] = (e, 1); key[(head[e], tail[e])] = (e, -1)
# curl: quads × links
r_, c_, v_ = [], [], []
for q, Q in enumerate(QV):
    for j in range(4):
        e, s = key[(Q[j], Q[(j + 1) % 4])]; r_.append(q); c_.append(e); v_.append(s)
nq = len(QV); CURL = coo_matrix((v_, (r_, c_)), shape=(nq, m)).tocsr()
# тетраедри і трикутники (як mono510.geometry)
TET, TSG = [], []
for p in itertools.permutations(range(3)):
    e0 = np.zeros(3, int); e0[p[0]] = 1; e1 = e0.copy(); e1[p[1]] = 1
    TET.append(np.stack([np.arange(n), idx(I + e0), idx(I + e1), idx(I + 1)], 1)); TSG += [int(round(np.linalg.det(np.eye(3)[list(p)])))]*n
TET = np.concatenate(TET); TSG = np.array(TSG); nT = len(TET)
tri = {}; TV = []; FI = np.zeros((nT, 4), int); FS = np.zeros((nT, 4), int)
for t, (v0, v1, v2, v3) in enumerate(TET):
    for k, (fa, c) in enumerate((((v1, v2, v3), 1), ((v0, v2, v3), -1), ((v0, v1, v3), 1), ((v0, v1, v2), -1))):
        s = tuple(sorted(fa))
        if s not in tri: tri[s] = len(TV); TV.append(fa)
        i = tri[s]; j, q, r = TV[i]; FI[t, k] = i; FS[t, k] = c*(1 if fa in ((j, q, r), (q, r, j), (r, j, q)) else -1)*TSG[t]
nS = len(TV)
def tsign(fa):
    i = tri[tuple(sorted(fa))]; j, q, r = TV[i]; return i, (1 if tuple(fa) in ((j, q, r), (q, r, j), (r, j, q)) else -1)
# quad = tri(a,b,c) + tri(a,c,d)
QT = np.zeros((nq, 2), int); QTS = np.zeros((nq, 2), int)
for q, (a, b, c, d) in enumerate(QV):
    QT[q, 0], QTS[q, 0] = tsign((a, b, c)); QT[q, 1], QTS[q, 1] = tsign((a, c, d))
# тетраедр у дуальному графі: сусіди через трикутник
nbr = [[] for _ in range(nT)]; own = {}
for t in range(nT):
    for k in range(4): own.setdefault(FI[t, k], []).append((t, k))
for i, lst in own.items():
    (t1, k1), (t2, k2) = lst; nbr[t1].append((t2, i, FS[t1, k1])); nbr[t2].append((t1, i, FS[t2, k2]))

def string(tA, tB):
    """Дуальний шлях tA → tB; n_tri такий, що потік виходить з tA (монополь +1) і входить у tB."""
    prev = {tA: None}; dq = deque([tA])
    while dq:
        t = dq.popleft()
        if t == tB: break
        for (u, i, s) in nbr[t]:
            if u not in prev: prev[u] = (t, i, s); dq.append(u)
    ntri = np.zeros(nS); t = tB
    while prev[t] is not None:
        tp, i, s = prev[t]; ntri[i] += s; t = tp
    return ntri

def charges(Bt):
    return np.rint((((Bt + np.pi) % (2*np.pi) - np.pi)[FI]*FS).sum(1)/(2*np.pi))

centre = lambda t: TET[t].mean(0) if False else I[TET[t]].astype(float).mean(0)
c0 = idx(np.array([2, 2, 2])); tA = 0*n + c0   # тетраедр перестановки 0 у вузлі c0
res = []
for r in range(1, L//2 + 1):
    if (r*DIR >= L//2 + 1).any(): break
    cB = idx(np.array([2, 2, 2]) + r*DIR); tB = cB
    ntri = string(tA, tB)
    Dq = 2*np.pi*(ntri[QT]*QTS).sum(1)
    sol = lsqr(CURL, -Dq, atol=1e-12, btol=1e-12, iter_lim=20000)[0]
    B = CURL @ sol + Dq; Eg = 0.5*(B**2).sum()
    Bt = (CURL[:0].shape and None)
    # заряди з потоків трикутників
    tri_curl = np.zeros(nS)
    for i, (a, b, c) in enumerate(TV):
        for (u, v) in ((a, b), (b, c), (c, a)):
            e, s = key[(u, v)]; tri_curl[i] += s*sol[e]
    Q = charges(tri_curl + 2*np.pi*ntri)
    # повна дія з cos від гаусового старту
    f = lambda A: (lambda Bq: ((1 - np.cos(Bq)).sum(), CURL.T @ np.sin(Bq)))(CURL @ A + Dq)
    opt = minimize(f, sol, jac=True, method="L-BFGS-B", options=dict(maxiter=5000, gtol=1e-9))
    res.append((r, Eg, opt.fun, Q[tA], Q[tB], int(np.abs(Q).sum())))
    print("r %2d  E_gauss/β %.5f  E_cos/β %.5f  Q_A %+d Q_B %+d  Σ|Q| %d" % res[-1], flush=True)
R = np.array(res); r = R[:, 0]
for col, nm in ((1, "gauss"), (2, "cos")):
    for rmin in (2, 3):
        s = r >= rmin; X = np.c_[np.ones(s.sum()), -1/r[s]]; (E2M, C), *_ = np.linalg.lstsq(X, R[s, col], rcond=None)
        print(f"{nm} fit r>={rmin}: 2M/β = {E2M:.4f}  M/β = {E2M/2:.4f}  C/β = {C:.4f}   A·C/β = {0.0224*C:.4f} (Дірак 1/4)")
np.save(f"/mnt/project-files/model/s52/q5/derive510_L{L}_{''.join(map(str,DIR))}.npy", R)
print("НЕ ДІЛИТИ на A(500) напряму: A на тому ж торі — efit510.py L DIR")
