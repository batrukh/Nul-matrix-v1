"""(510) Монополі квантових ниток як речовина: струми монополів ДеГранд–Тусена на (Кун × час).
Ґратка, дія, оновлення — ../q3/mc499.py (ізотропна дія β Σ(1−cos) по 4-петлях Куна і часових плакетах).
3-клітинки 4D-комплексу (Кун × час):
  тетраедр τ у шарі t          → часова компонента струму  m_τ(t)  (монополь «зараз», частинка в просторі);
  призма (трикутник σ) × [t,t+1] → просторова компонента m_σ(t)   (монополь перетинає грань σ).
Потік трикутника = Σ s·θ (три просторові нитки); потік бічної плакети нитки = та сама, що в дії.
m = (1/2π) Σ_грані ± wrap(потік). Збереження ∂∂ = 0: m_τ(t+1) − m_τ(t) = Σ_грані FS·m_σ(t) — перевіряється на кожному вимірі.
Спостережувані: ρ_τ = ⟨|m_τ|⟩ на тетраедр; ρ_J = Σ|m| / к-сть 3-клітинок; кластери струмів (довжина = Σ|m|),
обмотка часу W_t кластера = Σ m_τ(t0) по його тетраедрах (справжні частинки), просторові обмотки.
Контрольні точки кожні CKEV розгорток у <out>/ck/, resume автоматично.
Виклик: python mono510.py L Lt beta seed start(cold|hot) ntherm nmeas out
"""
import sys, os, time, json, itertools, numpy as np
sys.path.insert(0, "/mnt/project-files/model/s52/q3")
from mc499 import build, sweep, plaq, nb_seed
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def geometry(L, Lt, g):
    n, m = g["n"], g["m"]; tail, head = g["tail"], g["head"]
    I = np.array(list(itertools.product(range(L), repeat=3)))
    idx = lambda c: ((c[..., 0] % L)*L + (c[..., 1] % L))*L + (c[..., 2] % L)
    key = {}
    for e in range(m): key[(tail[e], head[e])] = (e, 1); key[(head[e], tail[e])] = (e, -1)
    TET, TSG = [], []
    for p in itertools.permutations(range(3)):
        e0 = np.zeros(3, int); e0[p[0]] = 1; e1 = e0.copy(); e1[p[1]] = 1
        sg = int(round(np.linalg.det(np.eye(3)[list(p)])))
        TET.append(np.stack([np.arange(n), idx(I + e0), idx(I + e1), idx(I + 1)], 1)); TSG += [sg]*n
    TET = np.concatenate(TET); TSG = np.array(TSG); nT = len(TET)
    tri = {}; TV = []
    FI = np.zeros((nT, 4), np.int64); FS = np.zeros((nT, 4), np.int64)
    for t, (v0, v1, v2, v3) in enumerate(TET):
        for k, (fa, c) in enumerate((((v1, v2, v3), 1), ((v0, v2, v3), -1), ((v0, v1, v3), 1), ((v0, v1, v2), -1))):
            s = tuple(sorted(fa))
            if s not in tri: tri[s] = len(TV); TV.append(fa)
            i = tri[s]; j, q, r = TV[i]
            cyc = 1 if fa in ((j, q, r), (q, r, j), (r, j, q)) else -1
            FI[t, k] = i; FS[t, k] = c*cyc*TSG[t]
    TV = np.array(TV); nS = len(TV)
    TE = np.zeros((nS, 3), np.int64); TSn = np.zeros((nS, 3), np.int64)
    for i, (a, b, c) in enumerate(TV):
        for j, (u, v) in enumerate(((a, b), (b, c), (c, a))): TE[i, j], TSn[i, j] = key[(u, v)]
    # перевірки: кожен трикутник у 2 тетраедрах з протилежними знаками; ∂∂ = 0 на нитках
    chk = np.zeros(nS, int); np.add.at(chk, FI.ravel(), FS.ravel()); assert (chk == 0).all()
    assert (np.bincount(FI.ravel(), None, nS) == 2).all()
    lk = np.zeros(m, int); np.add.at(lk, TE[FI].reshape(-1), (TSn[FI]*FS[..., None]).reshape(-1)); assert (lk == 0).all()
    # сусіди по трикутнику: два тетраедри (знак +1 і −1)
    own = np.zeros((nS, 2), np.int64)
    for t in range(nT):
        for k in range(4): own[FI[t, k], 0 if FS[t, k] > 0 else 1] = t
    return dict(nT=nT, nS=nS, FI=FI, FS=FS, TE=TE, TSn=TSn, own=own, TET=TET)

W = lambda x: (x + np.pi) % (2*np.pi) - np.pi

def currents(th, g, G, Lt):
    n, m = g["n"], g["m"]; S = th[:Lt*m].reshape(Lt, m); T = th[Lt*m:].reshape(Lt, n)
    tail, head = g["tail"], g["head"]; TE, TSn = G["TE"], G["TSn"]
    ftri = (S[:, TE]*TSn).sum(2)                                   # (Lt, nS) потік трикутника
    fpl = S + T[:, head] - np.roll(S, -1, 0) - T[:, tail]           # (Lt, m) бічна плакета нитки, як у дії
    mtet = np.rint((W(ftri)[:, G["FI"]]*G["FS"]).sum(2)/(2*np.pi)).astype(np.int64)        # (Lt, nT)
    # призма: ∂(σ×I) = Σ s·(плакета e) + σ(t+1) − σ(t)
    pr = (W(fpl)[:, TE]*TSn).sum(2) + W(np.roll(ftri, -1, 0)) - W(ftri)
    mpr = np.rint(pr/(2*np.pi)).astype(np.int64)                    # (Lt, nS)
    # збереження: m_τ(t+1) − m_τ(t) = Σ FS·m_σ(t)
    lhs = np.roll(mtet, -1, 0) - mtet; rhs = (mpr[:, G["FI"]]*G["FS"]).sum(2)
    viol = int(np.abs(lhs - rhs).sum())
    return mtet, mpr, viol

def clusters(mtet, mpr, G, Lt, L):
    """Кластери струмів на дуальному графі (вузол = (τ, t), 4-клітинка τ×[t−1/2...]). Повертає довжини, обмотки часу."""
    nT = G["nT"]; node = lambda t, tau: t*nT + tau
    t_, tau_ = np.nonzero(mtet)                                      # m_τ(t): ребро (τ, t−1) — (τ, t)
    a1 = node((t_ - 1) % Lt, tau_); b1 = node(t_, tau_); w1 = np.abs(mtet[t_, tau_])
    t2, s2 = np.nonzero(mpr)                                         # m_σ(t): ребро own0 — own1 у шарі t
    a2 = node(t2, G["own"][s2, 0]); b2 = node(t2, G["own"][s2, 1]); w2 = np.abs(mpr[t2, s2])
    if len(w1) + len(w2) == 0: return np.zeros(0, int), np.zeros(0, int)
    a = np.r_[a1, a2]; b = np.r_[b1, b2]; w = np.r_[w1, w2]; N = Lt*nT
    A = coo_matrix((np.ones(len(a)), (a, b)), shape=(N, N))
    nc, lab = connected_components(A, directed=False)
    cl = lab[a]; u, inv = np.unique(cl, return_inverse=True)
    length = np.bincount(inv, w)
    # обмотка часу: Σ m_τ(t0=0) по кластеру (ребра (τ,−1)—(τ,0))
    sel = t_ == 0; wt = np.zeros(len(u))
    if sel.any(): np.add.at(wt, inv[:len(w1)][sel], mtet[0, tau_[sel]])
    return length.astype(int), np.rint(wt).astype(int)

def main():
    L, Lt, beta, seed, start, nth, nme, out = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6]), int(sys.argv[7]), sys.argv[8]
    os.makedirs(out + "/ck", exist_ok=True)
    tag = f"kuhn_L{L}_T{Lt}_b{beta:.3f}_s{seed}_{start}"; ck = f"{out}/ck/{tag}.npz"
    if os.path.exists(f"{out}/{tag}.json"): print("done", tag); return
    g = build("kuhn", L, Lt); G = geometry(L, Lt, g)
    np.random.seed(seed); nb_seed(seed)
    if os.path.exists(ck):
        d = np.load(ck, allow_pickle=True); th = d["th"]; it = int(d["it"]); rec = list(d["rec"]); delta = float(d["delta"])
        LH = d["LH"]; WH = d["WH"]; nb_seed(seed + 1000*it)
    else:
        th = np.zeros(g["NL"]) if start == "cold" else np.random.uniform(-np.pi, np.pi, g["NL"]); it = 0; rec = []; delta = 1.0
        LH = np.zeros(4097, np.int64); WH = np.zeros(9, np.int64)
    t0 = time.time(); CKEV = 250; MEV = 5
    args = (g["PL"], g["PS"], g["ptr"], g["cp"], g["cj"])
    while it < nth + nme:
        acc = sweep(th, beta, *args, 2, 1, delta); it += 1
        if it <= nth and it % 20 == 0: delta = min(np.pi, delta*(1.1 if acc > 0.5 else 0.9))
        if it > nth and it % MEV == 0:
            ps, pt = plaq(th, g["PL"], g["PS"], g["typ"])
            mt, mp, viol = currents(th, g, G, Lt)
            ln, wt = clusters(mt, mp, G, Lt, L)
            np.add.at(LH, np.minimum(ln, 4096), 1); np.add.at(WH, np.clip(wt + 4, 0, 8), 1)
            big = int(ln.max()) if len(ln) else 0
            rec.append((ps, pt, np.abs(mt).mean(), (np.abs(mt).sum() + np.abs(mp).sum())/(mt.size + mp.size),
                        len(ln), big, int((wt != 0).sum()), int(np.abs(wt).sum()), viol, np.abs(mt).sum()/Lt))
        if it % CKEV == 0:
            np.savez(ck + ".tmp.npz", th=th, it=it, rec=np.array(rec).reshape(-1, 10), delta=delta, LH=LH, WH=WH)
            os.replace(ck + ".tmp.npz", ck)
    R = np.array(rec); nm = len(R)
    blocks = lambda c: [float(b.mean()) for b in np.array_split(R[:, c], 10)]
    res = dict(L=L, Lt=Lt, beta=beta, seed=seed, start=start, nth=nth, nme=nme, nmeas=nm, MEV=MEV,
               nT=G["nT"], nS=G["nS"], Ps=R[:, 0].mean(), Pt=R[:, 1].mean(),
               rho_tet=R[:, 2].mean(), rho_J=R[:, 3].mean(), ncl=R[:, 4].mean(), big=R[:, 5].mean(), big_max=int(R[:, 5].max()),
               nwind=R[:, 6].mean(), wind_abs=R[:, 7].mean(), viol=int(R[:, 8].sum()), nmono=R[:, 9].mean(),
               rho_tet_blocks=blocks(2), rho_J_blocks=blocks(3), big_blocks=blocks(5), wind_blocks=blocks(7), Ps_blocks=blocks(0),
               len_hist=LH.tolist(), wind_hist=WH.tolist(), sec=round(time.time() - t0, 1))
    json.dump(res, open(f"{out}/{tag}.json", "w")); np.save(f"{out}/{tag}_rec.npy", R.astype(np.float32))
    if os.path.exists(ck): os.remove(ck)
    print(tag, "Ps %.4f rho_tet %.4g rho_J %.4g big %.0f wind %.3f viol %d sec %.0f" % (res["Ps"], res["rho_tet"], res["rho_J"], res["big"], res["wind_abs"], res["viol"], res["sec"]), flush=True)

if __name__ == "__main__": main()
