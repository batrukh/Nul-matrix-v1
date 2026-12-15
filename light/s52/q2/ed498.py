"""(498) ED компактної U(1) квантових ниток на трикутному торі (крок 2). H/alpha = eps*sum E^2 - K*sum cos Phi.
Гаусс точно: дуальні висоти m_q (q0 зафіксована), E_geom = B^T m + winding - delta*s_e (s_e — стріла tau відносно геометрії).
Використання: python ed498.py Lx Ly hbar M seed wx"""
import sys, json, time, numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh, lobpcg
beta = 1.3; w = beta + np.sqrt(beta**2 - 1); fpp = 1 - beta/w; K = 2*beta*w**3

def lattice(Lx, Ly):
    idx = lambda x, y: (x % Lx) + Lx*(y % Ly)
    D = [(1, 0), (0, 1), (-1, 1)]; n = Lx*Ly
    L = lambda i, d: 3*i + d
    tail = np.repeat(np.arange(n), 3); head = np.array([idx(i % Lx + D[d][0], i//Lx + D[d][1]) for i in range(n) for d in range(3)])
    tri = []
    for i in range(n):
        x, y = i % Lx, i//Lx; i1 = idx(x+1, y); i2 = idx(x, y+1)
        tri.append([(L(i, 0), 1), (L(i1, 2), 1), (L(i, 1), -1)])          # up
        tri.append([(L(i1, 1), 1), (L(i2, 0), -1), (L(i1, 2), -1)])       # down
    B = np.zeros((len(tri), 3*n))
    for q, t in enumerate(tri):
        for e, s in t: B[q, e] += s
    return n, tail, head, B

def run(Lx, Ly, hbar, M, seed, wx, k=3):
    n, tail, head, B = lattice(Lx, Ly); m = B.shape[1]; nq = B.shape[0]
    eps = fpp*hbar**2/2; nbar = w**2/hbar; delta = nbar - np.round(nbar)
    rng = np.random.default_rng(seed); tau = rng.random(n); s = np.where(tau[head] > tau[tail], 1.0, -1.0)
    wind = np.zeros(m)
    if wx:
        for x in range(Lx): wind[3*x + 0] += wx      # x-links at y=0
    c = wind - delta*s
    ax = nq - 1; d = 2*M + 1; shape = (d,)*ax; mv = np.arange(-M, M + 1)
    diag = np.zeros(shape)
    for e in range(m):
        qs = [q for q in range(1, nq) if B[q, e] != 0]
        Ee = np.full((1,)*ax, c[e])
        for q in qs:
            sh = [1]*ax; sh[q - 1] = d; Ee = Ee + B[q, e]*mv.reshape(sh)
        diag = diag + eps*Ee**2
    diag = diag.ravel(); N = diag.size
    def mat(v):
        v = v.reshape(shape); out = diag.reshape(shape)*v
        for a in range(ax):
            sl_lo = [slice(None)]*ax; sl_hi = [slice(None)]*ax; sl_lo[a] = slice(0, d - 1); sl_hi[a] = slice(1, d)
            out[tuple(sl_hi)] -= K/2*v[tuple(sl_lo)]; out[tuple(sl_lo)] -= K/2*v[tuple(sl_hi)]
        lo = tuple([slice(0, d - 1)]*ax); hi = tuple([slice(1, d)]*ax)   # q0 move = shift all others by -1 / +1
        out[lo] -= K/2*v[hi]; out[hi] -= K/2*v[lo]
        return out.ravel()
    matm = lambda X: np.column_stack([mat(X[:, j]) for j in range(X.shape[1])]) if X.ndim == 2 else mat(X)
    op = LinearOperator((N, N), matvec=mat, matmat=matm, dtype=float)
    t0 = time.time(); rng2 = np.random.default_rng(0); X = rng2.standard_normal((N, k + 2))
    X[:, 0] = np.exp(-(diag - diag.min())/max(K, 1e-9))
    shift = diag.min() - 2*K*nq
    Pc = LinearOperator((N, N), matvec=lambda v: v/(diag - shift), matmat=lambda V: V/(diag - shift)[:, None], dtype=float)
    ev, vec = lobpcg(op, X, M=Pc, largest=False, tol=1e-7, maxiter=2000)
    o = np.argsort(ev)[:k]; ev = ev[o]; vec = vec[:, o]; g = vec[:, 0]
    # <cos Phi> = -<H_K>/(K*nq): H_K = <H> - <diag>
    Hk = ev[0] - float(np.dot(g*g, diag)); cosP = -Hk/(K*nq)
    edge = 0.0
    gt = (g*g).reshape(shape)
    for a in range(ax):
        sl = [slice(None)]*ax; sl[a] = [0, d - 1]; edge = max(edge, float(gt[tuple(sl)].sum()))
    return dict(Lx=Lx, Ly=Ly, hbar=hbar, M=M, seed=seed, wx=wx, eps=eps, K=K, delta=float(delta), E=[float(x) for x in ev],
                gap=float(ev[1] - ev[0]), cosP=float(cosP), edge_weight=edge, dim=N, sec=time.time() - t0)

if __name__ == "__main__":
    a = sys.argv[1:]; r = run(int(a[0]), int(a[1]), float(a[2]), int(a[3]), int(a[4]), int(a[5]))
    print(json.dumps(r))
