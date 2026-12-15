"""(510Б) Квантова «рана»: куля з β_in < β_c у морі фази Кулона β_out (Кун × час, ізотропна дія β_p Σ(1−cos)).
Зв'язок з класикою: у рані w → 0 ⇒ K = 2βw³ → 0 ⇒ β = √(K/2ε) → 0 — рана локально має малий β (великий g²).
Куля в просторі (усі шари часу) — статична область. Відстань — кубічні координати вузла від центру (L/2,L/2,L/2), періодично.
Клітинка (плакета/петля) — «у кулі», якщо її центроїд (середнє вершин) у кулі: β_p = β_in, інакше β_out.
Спостережувані за областями (in: r < R − 1; shell: R − 1 ≤ r < R + 1; out: r ≥ R + 1, за центроїдом):
  ⟨cos⟩ просторових і часових клітинок; густина струмів монополів (тетраедри і призми, mono510.currents);
  петлі Вільсона R×T ≤ 3×3 у площині (вісь 001, час), шлях цілком у in або цілком в out.
Виклик: python wound510b.py L Lt beta_in beta_out Rball seed cold|hot ntherm nmeas out   (Rball = 0 — однорідна β_out)
"""
import sys, os, time, json, numpy as np, numba as nb
sys.path.insert(0, "/mnt/project-files/model/s52/q3"); sys.path.insert(0, "/mnt/project-files/model/s52/q5")
from mc499 import build, nb_seed
from mono510 import geometry, currents

@nb.njit(cache=True)
def sweep_b(th, bp, PL, PS, ptr, cp, cj, nhit, nor, delta):
    NL = th.shape[0]; acc = 0
    for l in range(NL):
        re = 0.0; im = 0.0
        for a in range(ptr[l], ptr[l + 1]):
            p = cp[a]; j = cj[a]; s = PS[p, j]; ph = 0.0
            for i in range(4):
                if i != j: ph += PS[p, i]*th[PL[p, i]]
            ph *= s; re += bp[p]*np.cos(ph); im += bp[p]*np.sin(ph)
        A = np.sqrt(re*re + im*im); ar = np.arctan2(im, re); x = th[l]
        for h in range(nhit):
            y = x + delta*(2*np.random.random() - 1)
            dS = -A*(np.cos(y + ar) - np.cos(x + ar))
            if dS <= 0 or np.random.random() < np.exp(-dS): x = y; acc += 1
        th[l] = (x + np.pi) % (2*np.pi) - np.pi
        for r in range(nor):
            th[l] = (-th[l] - 2*ar + np.pi) % (2*np.pi) - np.pi
    return acc/(NL*nhit)

def main():
    L, Lt, bin_, bout, Rb, seed, start, nth, nme, out = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), sys.argv[7], int(sys.argv[8]), int(sys.argv[9]), sys.argv[10]
    os.makedirs(out + "/ck", exist_ok=True)
    tag = f"wound_L{L}_T{Lt}_bi{bin_:.2f}_bo{bout:.2f}_R{Rb:.1f}_s{seed}_{start}"; ck = f"{out}/ck/{tag}.npz"
    if os.path.exists(f"{out}/{tag}.json"): print("done", tag); return
    g = build("kuhn", L, Lt); G = geometry(L, Lt, g); n, m = g["n"], g["m"]
    import itertools
    X = np.array(list(itertools.product(range(L), repeat=3)), float)   # координати вузлів (idx = (x*L+y)*L+z)
    c0 = np.full(3, L/2)
    def rad(pts):  # pts (..., k, 3) вершини → відстань центроїда (з розгорткою періодичності відносно першої вершини)
        d = pts - pts[..., :1, :]; d -= L*np.round(d/L); cen = pts[..., 0, :] + d.mean(-2)
        v = cen - c0; v -= L*np.round(v/L); return np.sqrt((v**2).sum(-1))
    # клітинки дії: просторові (вершини 4-петлі) і часові (нитка: 2 вершини) — PL у порядку build: Lt блоків просторових, Lt блоків часових
    from mc499 import kuhn
    _, tail, head, QV, xl = kuhn(L)
    rq = rad(X[QV]); re_ = rad(X[np.stack([tail, head], 1)])
    rP = np.concatenate([rq]*Lt + [re_]*Lt)
    assert len(rP) == len(g["PL"])
    bp = np.where(rP < Rb, bin_, bout) if Rb > 0 else np.full(len(rP), bout)
    reg = lambda r: np.where(r < Rb - 1, 0, np.where(r < Rb + 1, 1, 2)) if Rb > 0 else np.full(r.shape, 2)
    regP = reg(rP); typ = g["typ"]
    rT = rad(X[G["TET"]]); regT = reg(rT)
    TV = np.array([[0]]); # трикутники: вершини з тетраедрів-власників
    own0 = G["own"][:, 0]; rS = rT[own0]; regS = reg(rS)
    # петлі Вільсона: вузли шляху v, v+e, ..., v+R e уздовж нитки типу 0 (001)
    nx = head[:n]; RM = 3
    path = [np.arange(n)]
    for r in range(RM): path.append(nx[path[-1]])
    path = np.array(path)                                        # (RM+1, n)
    rnode = rad(X[:, None, :])
    regW = np.array([np.where((rnode[path[:r + 2]] < Rb - 1).all(0), 0, np.where((rnode[path[:r + 2]] >= Rb + 1).all(0), 2, 1)) if Rb > 0 else np.full(n, 2) for r in range(RM)])  # (RM, n)
    np.random.seed(seed); nb_seed(seed)
    if os.path.exists(ck):
        d = np.load(ck); th = d["th"]; it = int(d["it"]); acc_ = {k[2:]: d[k] for k in d.files if k.startswith("a_")}; delta = float(d["delta"]); nb_seed(seed + 1000*it)
    else:
        th = np.zeros(g["NL"]) if start == "cold" else np.random.uniform(-np.pi, np.pi, g["NL"]); it = 0; delta = 1.0
        acc_ = dict(Ps=np.zeros(3), Pt=np.zeros(3), mt=np.zeros(3), mp=np.zeros(3), W=np.zeros((3, RM, RM)), nW=np.zeros(1), nP=np.zeros(1))
    cntP_s = np.array([((regP == k) & (typ == 0)).sum() for k in range(3)]); cntP_t = np.array([((regP == k) & (typ == 1)).sum() for k in range(3)])
    cntT = np.array([(regT == k).sum() for k in range(3)])*Lt; cntS = np.array([(regS == k).sum() for k in range(3)])*Lt
    args = (g["PL"], g["PS"], g["ptr"], g["cp"], g["cj"]); t0 = time.time(); CKEV = 250
    while it < nth + nme:
        a = sweep_b(th, bp, *args, 2, 1, delta); it += 1
        if it <= nth and it % 20 == 0: delta = min(np.pi, delta*(1.1 if a > 0.5 else 0.9))
        if it > nth and it % 5 == 0:
            ph = (g["PS"]*th[g["PL"]]).sum(1); c = np.cos(ph)
            acc_["Ps"] += np.bincount(regP[typ == 0], c[typ == 0], 3); acc_["Pt"] += np.bincount(regP[typ == 1], c[typ == 1], 3); acc_["nP"] += 1
            mt, mp, viol = currents(th, g, G, Lt); assert viol == 0
            acc_["mt"] += np.bincount(np.tile(regT, Lt), np.abs(mt).ravel(), 3); acc_["mp"] += np.bincount(np.tile(regS, Lt), np.abs(mp).ravel(), 3)
        if it > nth and it % 10 == 0:
            S = th[:Lt*m].reshape(Lt, m)[:, :n]; T = th[Lt*m:].reshape(Lt, n)
            Xr = [np.zeros((Lt, n))]
            for r in range(RM): Xr.append(Xr[-1] + S[:, path[r]])
            Ts = [np.zeros((Lt, n))]
            for s in range(RM): Ts.append(Ts[-1] + np.roll(T, -s, 0))
            for r in range(1, RM + 1):
                for s in range(1, RM + 1):
                    w = np.cos(Xr[r] + Ts[s][:, path[r]] - np.roll(Xr[r], -s, 0) - Ts[s]).mean(0)   # (n,)
                    for k in (0, 2):
                        sel = regW[r - 1] == k
                        if sel.any(): acc_["W"][k, r - 1, s - 1] += w[sel].mean()
            acc_["nW"] += 1
        if it % CKEV == 0:
            np.savez(ck + ".tmp.npz", th=th, it=it, delta=delta, **{"a_" + k: v for k, v in acc_.items()}); os.replace(ck + ".tmp.npz", ck)
    nP = acc_["nP"][0]; nW = acc_["nW"][0]
    res = dict(L=L, Lt=Lt, b_in=bin_, b_out=bout, R=Rb, seed=seed, start=start, nth=nth, nme=nme,
               Ps=(acc_["Ps"]/nP/np.maximum(cntP_s, 1)).tolist(), Pt=(acc_["Pt"]/nP/np.maximum(cntP_t, 1)).tolist(),
               rho_tet=(acc_["mt"]/nP/np.maximum(cntT, 1)).tolist(), rho_pr=(acc_["mp"]/nP/np.maximum(cntS, 1)).tolist(),
               W_in=(acc_["W"][0]/nW).tolist(), W_out=(acc_["W"][2]/nW).tolist(),
               nW_in=[int((regW[r] == 0).sum()) for r in range(RM)], cnt_tet=cntT.tolist(), sec=round(time.time() - t0, 1))
    json.dump(res, open(f"{out}/{tag}.json", "w"))
    if os.path.exists(ck): os.remove(ck)
    print(tag, "Ps in/sh/out", np.round(res["Ps"], 3), "rho_tet", np.round(res["rho_tet"], 5), "sec", res["sec"], flush=True)

if __name__ == "__main__": main()
