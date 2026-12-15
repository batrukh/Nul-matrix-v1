"""mc499x: як mc499, але анізотропно (гамільтонова межа): β_s = β/ξ, β_t = β·ξ, ξ = env XI; β_s·β_t = β² = K/2ε.
(499) Квантові нитки, крок 3: евклідова компактна U(1) Вільсона на (просторова ґратка) × час, періодично.
Просторова ґратка: 'kuhn' (розбиття Куна, 7 ниток на вузол, клітинки — 4-петлі тетраедрів, 18 на вузол, як rq351f.quads)
або 'cubic' (контроль П4: звичайна 4D гіперкубічна ґратка, β_c ≈ 1,011).
Дія S = β Σ_p (1 − cos θ_p) по всіх клітинках: просторові петлі в кожному шарі часу + часові плакети (нитка e, час t).
Ізотропно (β_s = β_t = β = √(K/2ε) = 1/g²). Оновлення: Метрополіс (NHIT спроб) + NOR overrelaxation, послідовно (numba).
Спостережувані: ⟨cos⟩ просторових і часових клітинок; петлі Вільсона R×T у площині (x, t), R,T ≤ 3.
Контрольні точки: стан + накопичені виміри кожні CKEV розгорток у ck/<tag>.npz, resume автоматично.
Виклик: python mc499.py lat L Lt beta seed start(cold|hot) ntherm nmeas [outdir]
"""
import numpy as np, numba as nb, sys, os, json, itertools, time

def kuhn(L):
    I = np.array(list(itertools.product(range(L), repeat=3))); n = L**3
    idx = lambda c: ((c[..., 0] % L)*L + (c[..., 1] % L))*L + (c[..., 2] % L)
    offs = [np.array(o) for o in itertools.product((0, 1), repeat=3) if any(o)]
    tail, head = [], []
    for o in offs: tail.append(np.arange(n)); head.append(idx(I + o))
    tail = np.concatenate(tail); head = np.concatenate(head)
    Q = []
    for p in itertools.permutations(range(3)):
        e0 = np.zeros(3, int); e0[p[0]] = 1; e1 = e0.copy(); e1[p[1]] = 1
        a, b, c, d = np.arange(n), idx(I + e0), idx(I + e1), idx(I + 1)
        Q += [np.stack(v, 1) for v in ((a, b, c, d), (a, b, d, c), (a, c, b, d))]
    QV = np.concatenate(Q)
    xl = np.arange(n)  # нитка v -> v+e_x: перші n ниток мають зсув offs[0]
    assert (offs[0] == [0, 0, 1]).all()  # offs[0] = (0,0,1): «вісь x» петель Вільсона = третя координата
    return n, tail, head, QV, xl

def cubic(L):
    I = np.array(list(itertools.product(range(L), repeat=3))); n = L**3
    idx = lambda c: ((c[..., 0] % L)*L + (c[..., 1] % L))*L + (c[..., 2] % L)
    E = np.eye(3, dtype=int); tail = np.concatenate([np.arange(n)]*3); head = np.concatenate([idx(I + E[a]) for a in range(3)])
    Q = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        Q.append(np.stack([np.arange(n), idx(I + E[a]), idx(I + E[a] + E[b]), idx(I + E[b])], 1))
    return n, tail, head, np.concatenate(Q), np.arange(n)  # перші n ниток — уздовж осі 0

def build(lat, L, Lt):
    n, tail, head, QV, xl = (kuhn if lat == "kuhn" else cubic)(L); m = len(tail)
    key = {}
    for e in range(m): key[(tail[e], head[e])] = (e, 1); key[(head[e], tail[e])] = (e, -1)
    k = QV.shape[1]; qE = np.zeros((len(QV), k), np.int64); qS = np.zeros((len(QV), k), np.int64)
    for q in range(len(QV)):
        for j in range(k): qE[q, j], qS[q, j] = key[(QV[q, j], QV[q, (j + 1) % k])]
    ke = np.bincount(qE.ravel(), minlength=m)
    sl = lambda t, e: (t % Lt)*m + e; tl = lambda t, v: Lt*m + (t % Lt)*n + v
    PL, PS, typ = [], [], []
    for t in range(Lt):  # просторові клітинки
        PL.append(sl(t, qE)); PS.append(qS); typ.append(np.zeros(len(qE), np.int8))
    e = np.arange(m)
    for t in range(Lt):  # часові плакети: tail(t)→head(t)→head(t+1)→tail(t+1)→tail(t)
        PL.append(np.stack([sl(t, e), tl(t, head), sl(t + 1, e), tl(t, tail)], 1))
        PS.append(np.tile([1, 1, -1, -1], (m, 1))); typ.append(np.ones(m, np.int8))
    PL = np.concatenate(PL).astype(np.int64); PS = np.concatenate(PS).astype(np.int64); typ = np.concatenate(typ)
    NL = Lt*(m + n)
    # CSR: для кожної нитки — (клітинка, позиція)
    flat = PL.ravel(); o = np.argsort(flat, kind="stable"); cnt = np.bincount(flat, minlength=NL)
    ptr = np.r_[0, np.cumsum(cnt)].astype(np.int64); cp = (o // 4).astype(np.int64); cj = (o % 4).astype(np.int64)
    return dict(n=n, m=m, NL=NL, PL=PL, PS=PS, typ=typ, ptr=ptr, cp=cp, cj=cj, ke=ke, xl=xl, tail=tail, head=head)

@nb.njit(cache=True)
def staple(th, l, PL, PS, ptr, cp, cj, wp):
    re = 0.0; im = 0.0
    for a in range(ptr[l], ptr[l + 1]):
        p = cp[a]; j = cj[a]; s = PS[p, j]; ph = 0.0
        for i in range(4):
            if i != j: ph += PS[p, i]*th[PL[p, i]]
        ph *= s  # cos(sθ + ph) = cos(θ + s·ph)
        re += wp[p]*np.cos(ph); im += wp[p]*np.sin(ph)
    return re, im

@nb.njit(cache=True)
def sweep(th, beta, PL, PS, ptr, cp, cj, wp, nhit, nor, delta):
    NL = th.shape[0]; acc = 0
    for l in range(NL):
        re, im = staple(th, l, PL, PS, ptr, cp, cj, wp); A = np.sqrt(re*re + im*im); ar = np.arctan2(im, re)
        x = th[l]
        for h in range(nhit):
            y = x + delta*(2*np.random.random() - 1)
            dS = -A*(np.cos(y + ar) - np.cos(x + ar))
            if dS <= 0 or np.random.random() < np.exp(-dS): x = y; acc += 1
        th[l] = (x + np.pi) % (2*np.pi) - np.pi
    for r in range(nor):
        for l in range(NL):
            re, im = staple(th, l, PL, PS, ptr, cp, cj, wp); ar = np.arctan2(im, re)
            th[l] = (-th[l] - 2*ar + np.pi) % (2*np.pi) - np.pi
    return acc/(NL*nhit)

@nb.njit(cache=True)
def plaq(th, PL, PS, typ):
    s0 = 0.0; s1 = 0.0; n0 = 0; n1 = 0
    for p in range(PL.shape[0]):
        ph = 0.0
        for i in range(4): ph += PS[p, i]*th[PL[p, i]]
        c = np.cos(ph)
        if typ[p] == 0: s0 += c; n0 += 1
        else: s1 += c; n1 += 1
    return s0/n0, s1/n1

def wilson(th, g, Lt, L, R=3, T=3):
    """Петлі R×T у площині (вісь x, час): x-нитки v→v+e_x (номери g['xl'], знак +), часові нитки у вузлі."""
    n, m = g["n"], g["m"]; S = th[:Lt*m].reshape(Lt, m)[:, g["xl"]]; Tt = th[Lt*m:].reshape(Lt, n)
    xs = g["head"][g["xl"]]  # сусід уздовж x
    W = np.zeros((R + 1, T + 1))
    # шляхи: X_r(v,t) = сума r x-ниток від v; T_s(v,t) = сума s часових від t
    Xr = [np.zeros((Lt, n))]; nxt = [np.arange(n)]
    for r in range(1, R + 1): Xr.append(Xr[-1] + S[:, nxt[-1]]); nxt.append(xs[nxt[-1]])
    Ts = [np.zeros((Lt, n))]
    for s in range(1, T + 1): Ts.append(Ts[-1] + np.roll(Tt, -(s - 1), 0))
    for r in range(1, R + 1):
        for s in range(1, T + 1):
            ph = Xr[r] + Ts[s][:, nxt[r]] - np.roll(Xr[r], -s, 0) - Ts[s]
            W[r, s] = np.cos(ph).mean()
    return W[1:, 1:]

def main():
    lat, L, Lt, beta, seed, start, nth, nme = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), sys.argv[6], int(sys.argv[7]), int(sys.argv[8])
    out = sys.argv[9] if len(sys.argv) > 9 else "/mnt/project-files/model/s52/q3/runs"
    os.makedirs(out + "/ck", exist_ok=True)
    tag = f"xi{os.environ.get('XI','1')}_{lat}_L{L}_T{Lt}_b{beta:.3f}_s{seed}_{start}"; ck = f"{out}/ck/{tag}.npz"
    if os.path.exists(f"{out}/{tag}.json"): print("done", tag); return
    g = build(lat, L, Lt); np.random.seed(seed); nb_seed(seed)
    if os.path.exists(ck):
        d = np.load(ck); th = d["th"]; it = int(d["it"]); ser = list(map(tuple, d["ser"])); Ws = list(d["Ws"]); delta = float(d["delta"])
        st = d["rng"]; nb_seed(seed + 1000*it)
    else:
        th = np.zeros(g["NL"]) if start == "cold" else np.random.uniform(-np.pi, np.pi, g["NL"])
        if start == "mixed":  # змішаний старт: шари часу t < Lt/2 холодні (і їхні часові нитки), решта гарячі — межа фаз, перемагає стійка
            m_, n_ = g["m"], g["n"]; th[:(Lt//2)*m_] = 0; th[Lt*m_:Lt*m_ + (Lt//2)*n_] = 0
        it = 0; ser = []; Ws = []; delta = 1.0
    t0 = time.time(); CKEV = 500
    XI = float(os.environ.get("XI", "1")); wp = np.where(g["typ"] == 0, beta/XI, beta*XI)
    args = (g["PL"], g["PS"], g["ptr"], g["cp"], g["cj"], wp)
    while it < nth + nme:
        a = sweep(th, beta, *args, 2, 1, delta); it += 1
        if it <= nth and it % 20 == 0: delta = min(np.pi, delta*(1.1 if a > 0.5 else 0.9))
        if it > nth:
            ser.append(plaq(th, g["PL"], g["PS"], g["typ"]))
            if it % 10 == 0: Ws.append(wilson(th, g, Lt, L))
        if it % CKEV == 0:
            np.savez(ck + ".tmp.npz", th=th, it=it, ser=np.array(ser).reshape(-1, 2), Ws=np.array(Ws).reshape(-1, 3, 3), delta=delta, rng=0)
            os.replace(ck + ".tmp.npz", ck)
    ser = np.array(ser); Ws = np.array(Ws); np_s = (g["typ"] == 0).sum(); np_t = (g["typ"] == 1).sum()
    P = (ser[:, 0]*np_s + ser[:, 1]*np_t)/(np_s + np_t)
    res = dict(xi=float(os.environ.get("XI", "1")), lat=lat, L=L, Lt=Lt, beta=beta, seed=seed, start=start, nth=nth, nme=nme, Ps=ser[:, 0].mean(), Pt=ser[:, 1].mean(), P=P.mean(),
               chi=float((np_s + np_t)*P.var()), W=Ws.mean(0).tolist(), nplaq=int(np_s + np_t), nlinks=int(g["NL"]),
               ke=np.unique(g["ke"]).tolist(), P_blocks=[float(b.mean()) for b in np.array_split(P, 10)],
               W_blocks=[np.array(b).mean(0).tolist() for b in np.array_split(Ws, 10)], sec=round(time.time() - t0, 1))
    json.dump(res, open(f"{out}/{tag}.json", "w")); np.save(f"{out}/{tag}_P.npy", P.astype(np.float32))
    if os.path.exists(ck): os.remove(ck)
    print(tag, "P", round(res["P"], 4), "chi", round(res["chi"], 2), "sec", res["sec"], flush=True)

@nb.njit(cache=True)
def nb_seed(s): np.random.seed(s)

if __name__ == "__main__": main()
