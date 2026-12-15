"""(499Ф) Фотон у фазі Кулона: кореляції C_ab(τ, p) операторів O_a(p,t) = Σ_x e^{ipz} sin θ_q(x,t) для 18 типів 4-петель Куна.
Динаміка — mc499 (ізотропна Вільсонова дія, Метрополіс + overrelaxation). Виміри кожні 2 розгортки; 10 блоків для похибок.
Контрольні точки ck/<tag>.npz кожні 250 розгорток, resume автоматично.
Виклик: python mc499p.py L Lt beta seed start ntherm nmeas [outdir]
"""
import sys, os, time, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc499 as M

def main():
    L, Lt, beta, seed, start, nth, nme = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
    out = sys.argv[8] if len(sys.argv) > 8 else "/mnt/project-files/model/s52/q3/runs_p"
    os.makedirs(out + "/ck", exist_ok=True)
    tag = f"ph_L{L}_T{Lt}_b{beta:.3f}_s{seed}_{start}"; ck = f"{out}/ck/{tag}.npz"
    if os.path.exists(f"{out}/{tag}.npz"): print("done", tag); return
    g = M.build("kuhn", L, Lt); n, m = g["n"], g["m"]; nq = 18*n
    PLs = g["PL"][:Lt*nq].reshape(Lt, nq, 4); PSs = g["PS"][:Lt*nq].reshape(Lt, nq, 4)
    z = np.arange(n) % L; K = (1, 2); ph = np.stack([np.exp(1j*2*np.pi*k*z/L) for k in K], 1)  # n × 2
    NB = 10; meas_per_block = max(1, (nme // 2) // NB)
    np.random.seed(seed); M.nb_seed(seed)
    C = np.zeros((NB, Lt, 18, 18, len(K)), np.complex128); cnt = np.zeros(NB); Pser = []
    if os.path.exists(ck):
        d = np.load(ck); th = d["th"]; it = int(d["it"]); C = d["C"]; cnt = d["cnt"]; Pser = list(d["P"]); delta = float(d["delta"]); M.nb_seed(seed + 1000*it)
    else:
        th = np.zeros(g["NL"]) if start == "cold" else np.random.uniform(-np.pi, np.pi, g["NL"]); it = 0; delta = 1.0
    args = (g["PL"], g["PS"], g["ptr"], g["cp"], g["cj"]); t0 = time.time(); im = 0 if it <= nth else (it - nth)//2
    while it < nth + nme:
        a = M.sweep(th, beta, *args, 2, 1, delta); it += 1
        if it <= nth and it % 20 == 0: delta = min(np.pi, delta*(1.1 if a > 0.5 else 0.9))
        if it > nth and (it - nth) % 2 == 0:
            ang = (th[PLs]*PSs).sum(-1)  # Lt × nq
            s = np.sin(ang).reshape(Lt, 18, n)
            O = np.einsum("tan,nk->tak", s, ph)  # Lt × 18 × 2
            b = min(NB - 1, im // meas_per_block); im += 1
            for tau in range(Lt):
                C[b, tau] += np.einsum("tak,tbk->abk", np.roll(O, -tau, 0), O.conj())/Lt
            cnt[b] += 1; Pser.append(np.cos(ang).mean())
        if it % 250 == 0:
            np.savez(ck + ".tmp.npz", th=th, it=it, C=C, cnt=cnt, P=np.array(Pser), delta=delta); os.replace(ck + ".tmp.npz", ck)
    C = C/np.maximum(cnt, 1)[:, None, None, None, None]
    np.savez(f"{out}/{tag}.npz", C=C.astype(np.complex64), cnt=cnt, P=np.array(Pser, np.float32), L=L, Lt=Lt, beta=beta, seed=seed, K=np.array(K), sec=time.time() - t0)
    if os.path.exists(ck): os.remove(ck)
    print(tag, "Ps", round(float(np.mean(Pser)), 4), "sec", round(time.time() - t0, 1), flush=True)

if __name__ == "__main__": main()
