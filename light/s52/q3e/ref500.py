"""(500) Еталон вільного (гаусового, некомпактного) поля на Кун × час: точні петлі Вільсона через Фур'є.
S = (β/2) Σ_p θ_p²; ln W(C) = −(1/2β) Jᵀ G J, G = (MᵀM)^+ (калібрувальна нульова мода відкидається, J збережений).
F(R,T) = ½ JᵀGJ при β = 1. Вихід: F для осі z (0,0,1) і діагоналі (0,1,1) (довгі нитки; (1,1,1) еквівалентна осі z за симетрією Куна S4), статичний V(R) (Lt велике), швидкість світла c.
Виклик: python ref500.py lat(kuhn|cubic) L Lt Rmax Tmax out.npz
"""
import numpy as np, itertools, sys

def cells(lat):
    if lat == "kuhn":
        offs = [o for o in itertools.product((0, 1), repeat=3) if any(o)]
        quads = []
        for p in itertools.permutations(range(3)):
            e0 = np.zeros(3, int); e0[p[0]] = 1; e1 = e0.copy(); e1[p[1]] = 1
            a, b, c, d = np.zeros(3, int), e0, e1, np.ones(3, int)
            quads += [(a, b, c, d), (a, b, d, c), (a, c, b, d)]
    else:
        offs = [(0, 0, 1), (0, 1, 0), (1, 0, 0)]; E = np.eye(3, dtype=int); quads = []
        for a, b in ((0, 1), (0, 2), (1, 2)):
            z = np.zeros(3, int); quads.append((z, E[a], E[a] + E[b], E[b]))
    offs = [np.array(o) for o in offs]
    def edge(u, w):
        dd = w - u
        for i, o in enumerate(offs):
            if (dd == o).all(): return i, u, 1
            if (-dd == o).all(): return i, w, -1
        raise ValueError(dd)
    P = []  # кожна клітинка: список (тип нитки 0..ns-1 просторова / ns = часова, зсув (x,y,z,t), знак)
    for q in quads:
        P.append([(i, (*s, 0), sg) for i, s, sg in (edge(q[j], q[(j + 1) % 4]) for j in range(4))])
    ns = len(offs)
    for i, o in enumerate(offs):
        P.append([(i, (0, 0, 0, 0), 1), (ns, (*o, 0), 1), (i, (0, 0, 0, 1), -1), (ns, (0, 0, 0, 0), -1)])
    return offs, P

def Mk(P, nl, K):  # K: (N,4) імпульси → M (N, ncell, nl)
    M = np.zeros((len(K), len(P), nl), complex)
    for c, cell in enumerate(P):
        for i, s, sg in cell: M[:, c, i] += sg*np.exp(1j*K @ np.array(s, float))
    return M

def greens(P, nl, L, Lt):
    ks = 2*np.pi*np.arange(L)/L; kt = 2*np.pi*np.arange(Lt)/Lt
    K = np.array(list(itertools.product(ks, ks, ks, kt)))
    G = np.zeros((len(K), nl, nl), complex)
    for a in range(0, len(K), 20000):
        M = Mk(P, nl, K[a:a + 20000]); A = np.conj(np.transpose(M, (0, 2, 1))) @ M
        w, v = np.linalg.eigh(A); wi = np.where(w > 1e-9*max(1, w.max()), 1/np.where(w > 1e-12, w, 1), 0)
        G[a:a + 20000] = (v*wi[:, None, :]) @ np.conj(np.transpose(v, (0, 2, 1)))
    return K, G

def loopF(K, G, typ, step, R, T, ns, N):
    J = np.zeros((len(K), G.shape[1]), complex); ph = lambda s: np.exp(-1j*K @ np.array(s, float))
    for j in range(R):
        J[:, typ] += ph((*(j*step), 0)) - ph((*(j*step), T))
    for s in range(T):
        J[:, ns] += ph((*(R*step), s)) - ph((0, 0, 0, s))
    return 0.5*np.real(np.einsum("ki,kij,kj->", np.conj(J), G, J))/N

def main():
    lat, L, Lt, Rm, Tm, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    offs, P = cells(lat); ns = len(offs); nl = ns + 1
    K, G = greens(P, nl, L, Lt); N = len(K)
    dirs = {"z": (0, np.array([0, 0, 1]))}
    if lat == "kuhn": dirs["d011"] = ([i for i, o in enumerate(offs) if (o == [0, 1, 1]).all()][0], np.array([0, 1, 1]))
    res = {}
    for nm, (typ, step) in dirs.items():
        F = np.zeros((Rm + 1, Tm + 1))
        for R in range(1, Rm + 1):
            for T in range(1, Tm + 1): F[R, T] = loopF(K, G, typ, step, R, T, ns, N)
        res["F_" + nm] = F
    # швидкість світла: найменше ненульове власне значення MᵀM при малому k_z, k_t = 0 → ω² ≈ λ (часова плакета дає ω²)
    kk = 2*np.pi/np.array([64, 128, 256]); cs = []
    for k in kk:
        A = Mk(P, nl, np.array([[0, 0, k, 0]])); A = (np.conj(A[0].T) @ A[0])[:ns, :ns]
        # фізичні (поперечні) моди: просторова частина без часу; ω² з часової плакети = |1−e^{iω}|² ≈ ω² на кожну нитку
        Bm = np.conj(Mk(P, nl, np.array([[0, 0, k, 0]]))[0][:len(P) - ns, :ns].T) @ Mk(P, nl, np.array([[0, 0, k, 0]]))[0][:len(P) - ns, :ns]
        w = np.sort(np.linalg.eigvalsh(Bm)); cs.append(np.sqrt(w[w > 1e-12*max(1, w.max())][:2])/k)
    res["c"] = np.array(cs); res["L"] = L; res["Lt"] = Lt
    np.savez(out, **res)
    for nm in dirs: print(nm, "F(R,T) β=1:\n", np.round(res["F_" + nm][1:, 1:], 4))
    print("c (дві поперечні, k→0):", np.round(res["c"], 4))

if __name__ == "__main__": main()
