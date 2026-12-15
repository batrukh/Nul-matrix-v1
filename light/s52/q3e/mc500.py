"""(500) Квантові нитки: петлі Вільсона R×T до 6×6 у фазі Кулона (Кун × час або кубічна) → V(R), e²_R.
Ґратка, дія, оновлення — з ../q3/mc499.py (build, sweep, plaq; ізотропна дія β Σ(1−cos)).
Напрямки петель: Кун — тип 0 (0,0,1) і тип 2 (0,1,1); кубічна — тип 0.
Контрольні точки кожні 250 розгорток у <out>/ck/, resume автоматично. Вимір петель кожні 5 розгорток.
Виклик: python mc500.py lat L Lt beta seed start ntherm nmeas outdir
"""
import sys, os, time, json, numpy as np
sys.path.insert(0, "/mnt/project-files/model/s52/q3")
from mc499 import build, sweep, plaq, nb_seed
RM = 6; TM = 6

def wilson(th, g, Lt, typ):
    n, m = g["n"], g["m"]; idx = typ*n + np.arange(n)
    S = th[:Lt*m].reshape(Lt, m)[:, idx]; Tt = th[Lt*m:].reshape(Lt, n); nxt0 = g["head"][idx]
    Xr = [np.zeros((Lt, n))]; nxt = [np.arange(n)]
    for r in range(RM): Xr.append(Xr[-1] + S[:, nxt[-1]]); nxt.append(nxt0[nxt[-1]])
    Ts = [np.zeros((Lt, n))]
    for s in range(TM): Ts.append(Ts[-1] + np.roll(Tt, -s, 0))
    W = np.zeros((RM, TM))
    for r in range(1, RM + 1):
        for s in range(1, TM + 1):
            W[r - 1, s - 1] = np.cos(Xr[r] + Ts[s][:, nxt[r]] - np.roll(Xr[r], -s, 0) - Ts[s]).mean()
    return W

def main():
    lat, L, Lt, beta, seed, start, nth, nme, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), sys.argv[6], int(sys.argv[7]), int(sys.argv[8]), sys.argv[9]
    os.makedirs(out + "/ck", exist_ok=True)
    tag = f"{lat}_L{L}_T{Lt}_b{beta:.3f}_s{seed}_{start}"; ck = f"{out}/ck/{tag}.npz"
    if os.path.exists(f"{out}/{tag}.npz"): print("done", tag); return
    g = build(lat, L, Lt); types = [0, 2] if lat == "kuhn" else [0]
    np.random.seed(seed); nb_seed(seed)
    if os.path.exists(ck):
        d = np.load(ck); th = d["th"]; it = int(d["it"]); ser = list(d["ser"]); Ws = list(d["Ws"]); delta = float(d["delta"]); nb_seed(seed + 1000*it)
    else:
        th = np.zeros(g["NL"]) if start == "cold" else np.random.uniform(-np.pi, np.pi, g["NL"]); it = 0; ser = []; Ws = []; delta = 1.0
    args = (g["PL"], g["PS"], g["ptr"], g["cp"], g["cj"]); t0 = time.time()
    while it < nth + nme:
        a = sweep(th, beta, *args, 2, 1, delta); it += 1
        if it <= nth and it % 20 == 0: delta = min(np.pi, delta*(1.1 if a > 0.5 else 0.9))
        if it > nth:
            ser.append(plaq(th, g["PL"], g["PS"], g["typ"]))
            if it % 5 == 0: Ws.append(np.array([wilson(th, g, Lt, t) for t in types]))
        if it % 250 == 0:
            np.savez(ck + ".tmp.npz", th=th, it=it, ser=np.array(ser).reshape(-1, 2), Ws=np.array(Ws).reshape(-1, len(types), RM, TM), delta=delta)
            os.replace(ck + ".tmp.npz", ck)
    ser = np.array(ser); Ws = np.array(Ws)
    np.savez(f"{out}/{tag}.npz", Ws=Ws.astype(np.float32), ser=ser.astype(np.float32), types=types, beta=beta, L=L, Lt=Lt, sec=time.time() - t0)
    if os.path.exists(ck): os.remove(ck)
    print(tag, "Ps", round(ser[:, 0].mean(), 4), "W66", np.round(Ws.mean(0)[:, -1, -1], 4), "sec", round(time.time() - t0, 1), flush=True)

if __name__ == "__main__": main()
