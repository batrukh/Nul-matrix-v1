"""(564) Компактна U(1) на Куні з ДВОМА класами просторових 4-петель: A (6/вузол, усі нитки вздовж ±g_a, k_e=12)
і B (12/вузол, дві граневі діагоналі). β_A = 2β/(1+r), β_B = r·β_A (вільний фотон у квадратичному порядку той самий, що при r=1),
часові плакети — β. r=1 відтворює mc499 (перевірено). Режими:
  P  : ряд ⟨cos⟩ (просторові/часові) на кожній розгортці -> json + _P.npy (гістограми, автокореляції);
  ph : кореляції 18 петльових операторів при p=2πk/L, k=1,2 (як mc499p).
Старт: cold | hot | mixed (половина ґратки за z cold, половина hot). Контрольні точки кожні 250 розгорток, resume.
Виклик: python mc564.py mode L Lt beta r seed start ntherm nmeas outdir
"""
import sys, os, time, json, numpy as np, numba as nb
sys.path.insert(0, '/mnt/project-files/model/s52/q3'); import mc499 as M

@nb.njit(cache=True)
def staple(th, l, PL, PS, bw, ptr, cp, cj):
    re = 0.0; im = 0.0
    for a in range(ptr[l], ptr[l + 1]):
        p = cp[a]; j = cj[a]; s = PS[p, j]; ph = 0.0
        for i in range(4):
            if i != j: ph += PS[p, i]*th[PL[p, i]]
        ph *= s
        re += bw[p]*np.cos(ph); im += bw[p]*np.sin(ph)
    return re, im

@nb.njit(cache=True)
def sweep(th, PL, PS, bw, ptr, cp, cj, nhit, nor, delta):
    NL = th.shape[0]; acc = 0
    for l in range(NL):
        re, im = staple(th, l, PL, PS, bw, ptr, cp, cj); A = np.sqrt(re*re + im*im); ar = np.arctan2(im, re)
        x = th[l]
        for h in range(nhit):
            y = x + delta*(2*np.random.random() - 1)
            dS = -A*(np.cos(y + ar) - np.cos(x + ar))
            if dS <= 0 or np.random.random() < np.exp(-dS): x = y; acc += 1
        th[l] = (x + np.pi) % (2*np.pi) - np.pi
    for r in range(nor):
        for l in range(NL):
            re, im = staple(th, l, PL, PS, bw, ptr, cp, cj); ar = np.arctan2(im, re)
            th[l] = (-th[l] - 2*ar + np.pi) % (2*np.pi) - np.pi
    return acc/(NL*nhit)

@nb.njit(cache=True)
def nb_seed(s): np.random.seed(s)

def setup(L, Lt, beta, r):
    g = M.build("kuhn", L, Lt); n, m = g["n"], g["m"]; nq = 18*n
    ke = g["ke"]; qE = g["PL"][:nq] % m          # просторові клітинки шару t=0: номери ниток
    clsA = (ke[qE] == 12).all(1)                 # клас A: усі 4 нитки з k_e=12
    assert clsA.sum() == 6*n, clsA.sum()
    bA = 2*beta/(1 + r); bB = r*bA
    bw = np.full(len(g["PL"]), beta)
    bw[:Lt*nq] = np.tile(np.where(clsA, bA, bB), Lt)
    return g, bw, clsA

def main():
    mode, L, Lt, beta, r, seed, start, nth, nme, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), sys.argv[7], int(sys.argv[8]), int(sys.argv[9]), sys.argv[10]
    os.makedirs(out + "/ck", exist_ok=True)
    tag = f"{mode}_L{L}_T{Lt}_b{beta:.4f}_r{r:.2f}_s{seed}_{start}"; ck = f"{out}/ck/{tag}.npz"
    fin = f"{out}/{tag}." + ("json" if mode == "P" else "npz")
    if os.path.exists(fin): print("done", tag); return
    g, bw, clsA = setup(L, Lt, beta, r); n, m = g["n"], g["m"]; nq = 18*n; typ = g["typ"]
    PL, PS = g["PL"], g["PS"]; args = (PL, PS, bw, g["ptr"], g["cp"], g["cj"])
    np.random.seed(seed); nb_seed(seed)
    if mode == "ph":
        PLs = PL[:Lt*nq].reshape(Lt, nq, 4); PSs = PS[:Lt*nq].reshape(Lt, nq, 4)
        z = np.arange(n) % L; K = (1, 2); phs = np.stack([np.exp(1j*2*np.pi*k*z/L) for k in K], 1)
        NB = 10; mpb = max(1, (nme//2)//NB); C = np.zeros((NB, Lt, 18, 18, 2), np.complex128); cnt = np.zeros(NB)
    ser = []
    if os.path.exists(ck):
        d = np.load(ck); th = d["th"]; it = int(d["it"]); ser = [tuple(x) for x in d["ser"]]; delta = float(d["delta"]); nb_seed(seed + 1000*it)
        if mode == "ph": C = d["C"]; cnt = d["cnt"]
    else:
        it = 0; delta = 1.0
        if start == "cold": th = np.zeros(g["NL"])
        elif start == "hot": th = np.random.uniform(-np.pi, np.pi, g["NL"])
        else:  # mixed: нитки з хвостом у z < L/2 гарячі (просторові всіх шарів і часові)
            th = np.zeros(g["NL"]); hotv = (np.arange(n) % L) < L//2
            sp = np.tile(hotv[g["tail"]], Lt); tm = np.tile(hotv, Lt); mask = np.r_[sp, tm]
            th[mask] = np.random.uniform(-np.pi, np.pi, mask.sum())
    t0 = time.time(); im = 0 if it <= nth else (it - nth)//2
    while it < nth + nme:
        a = sweep(th, *args, 2, 1, delta); it += 1
        if it <= nth and it % 20 == 0: delta = min(np.pi, delta*(1.1 if a > 0.5 else 0.9))
        if it > nth:
            if mode == "P": ser.append(M.plaq(th, PL, PS, typ))
            elif (it - nth) % 2 == 0:
                ang = (th[PLs]*PSs).sum(-1); s = np.sin(ang).reshape(Lt, 18, n)
                O = np.einsum("tan,nk->tak", s, phs); b = min(NB - 1, im//mpb); im += 1
                for tau in range(Lt): C[b, tau] += np.einsum("tak,tbk->abk", np.roll(O, -tau, 0), O.conj())/Lt
                cnt[b] += 1; ser.append((np.cos(ang).mean(), 0.0))
        if it % 100 == 0:
            kw = dict(th=th, it=it, ser=np.array(ser).reshape(-1, 2), delta=delta)
            if mode == "ph": kw.update(C=C, cnt=cnt)
            np.savez(ck + ".tmp.npz", **kw); os.replace(ck + ".tmp.npz", ck)
    ser = np.array(ser)
    if mode == "P":
        nps = (typ == 0).sum(); npt = (typ == 1).sum(); P = (ser[:, 0]*nps + ser[:, 1]*npt)/(nps + npt)
        res = dict(L=L, Lt=Lt, beta=beta, r=r, seed=seed, start=start, nth=nth, nme=nme, Ps=float(ser[:, 0].mean()), Pt=float(ser[:, 1].mean()),
                   P=float(P.mean()), chi=float((nps + npt)*P.var()), sec=round(time.time() - t0, 1))
        json.dump(res, open(fin, "w")); np.save(f"{out}/{tag}_P.npy", P.astype(np.float32))
        print(tag, "P", round(res["P"], 4), "sec", res["sec"], flush=True)
    else:
        C = C/np.maximum(cnt, 1)[:, None, None, None, None]
        np.savez(fin, C=C.astype(np.complex64), cnt=cnt, P=ser[:, 0].astype(np.float32), L=L, Lt=Lt, beta=beta, r=r, seed=seed, sec=time.time() - t0)
        print(tag, "Ps", round(float(ser[:, 0].mean()), 4), "sec", round(time.time() - t0, 1), flush=True)
    if os.path.exists(ck): os.remove(ck)

if __name__ == "__main__": main()
