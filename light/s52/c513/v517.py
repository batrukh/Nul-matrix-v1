"""(517-2) v517: копія v512f; ЄДИНІ зміни — ℓ стріл з ELL (Q.run ell=ELL), тег H_ell…, теки c513/runs. (512П-3) v512f: копія v512e; ЄДИНА зміна — знімки лише на t 8, 11, 14, 17, 20 (тег F_). Нижче опис v512e. (512П) v512e: копія v512k; ЄДИНІ зміни — знімки z, ψ кожну 1 од. (для рельєфу Матриці до самонародження світу) і тег E_. Нижче опис v512k. (512Ж) v512k: копія v512s + знімки z, ψ кожні 50 од. (runs/K_…_t{t}.npz). (512Д) v512s: копія v512 + знімок z, ψ наприкінці (runs/S_…npz). (512Г) v512: копія b512; ЄДИНІ зміни — s.tc = TC (10-й аргумент, типово 0,01, як t484) і тег V_…_tc. Нижче опис b512. (512Б) b512: w512 + посадка світу-кулі R у мить tplant (центр — вузол, найдальший від зарядів) + міри «мішка»: C і cos(arg P) 4-петель усередині світу (ψ>0) і зовні. Аргументи: s0 зерно d T L α ax R tplant. Опис w512: (512) Т2: копія w483 (фізика без змін); тег з α і зерном; міра C (ε₀-штраф на живих вузлах) і ρ живих кожну 1 од. Опис w483: (483) копія b478.py без змін фізики: запис кожні 0,1 од., ψ>0 вузлів, до 40 зарядів; runs → r483/runs; ax=z через 7-й аргумент. Нижче — опис b478: (478) B: копія r472/mono472.py без змін фізики (runs → r478/runs). (472) пара монополь–антимонополь голономії в Матриці 3D (база rq351f+fastpatch, Кун). python3 mono472.py s0 seed d [T L ac]
Посадка: z_e = |z|·e^{iA_e}, A(a→b) = ½Ω_+(a,b) − ½Ω_−(a,b) (Ω — знаковий тілесний кут трикутника (n̂, a−x, b−x)), монополі в центроїдах тетраедрів на відстані d уздовж x.
Детектор: заряд тетраедра = Σ кутів 4 граней назовні / 2π (головні значення). Контрольні точки кожні 10 од., resume."""
import sys, os, json, time, numpy as np
R = "/mnt/project-files/model/s52"; sys.path[:0] = [R + "/r447", R + "/r396", R + "/r351", R]
AX = sys.argv[7] if len(sys.argv) > 7 else "x"
import fastpatch; fastpatch.install(); import rq351f as Q
s0 = float(sys.argv[1]); seed = int(sys.argv[2]); d = int(sys.argv[3]); T = float(sys.argv[4]) if len(sys.argv) > 4 else 300.0
L = int(sys.argv[5]) if len(sys.argv) > 5 else 16; ac = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
H = 0.36; DT = 0.005
ELL = float(os.environ.get("ELL", "4")); D = "/mnt/project-files/model/s52/c513/runs"; os.makedirs(D, exist_ok=True)
RB = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0; TP = float(sys.argv[9]) if len(sys.argv) > 9 else 30.0; TC = float(sys.argv[10]) if len(sys.argv) > 10 else 0.01
tag = f"H_ell{ELL:g}_tc{TC:g}_s{s0:g}_d{d}_a{ac:g}_r{seed}_R{RB:g}_L{L}_T{T:g}"; out = f"{D}/{tag}.json"; ckf = f"{D}/{tag}_ck.npz"
if os.path.exists(out): sys.exit()
s, f, mod, z, psi = Q.run(L=L, seed=seed, s0=s0, h=H, ac=ac, check=1, ell=ELL); s.tc = TC
n = f.n; X = f.ijk.astype(float)
# --- тетраедри Куна: кожні 3 послідовні рядки quads з одним набором вершин
QV = mod.QV; tets = np.unique(np.sort(QV, 1), axis=0)
ekey = {}
for e, (a, b) in enumerate(zip(f.tail, f.head)): ekey[(a, b)] = (e, 1); ekey[(b, a)] = (e, -1)
def unwrap(p, ref): return ref + ((p - ref + L/2) % L - L/2)
faces = []; fsg = []                       # для кожного тетраедра 4 грані (p,q,r) з обходом назовні
for t in tets:
    P = np.array([unwrap(X[v], X[t[0]]) for v in t]); c = P.mean(0); fl = []
    for k in range(4):
        tri = [t[j] for j in range(4) if j != k]; Pt = np.array([unwrap(X[v], X[t[0]]) for v in tri])
        nrm = np.cross(Pt[1] - Pt[0], Pt[2] - Pt[0]); 
        if nrm @ (Pt.mean(0) - c) < 0: tri = [tri[0], tri[2], tri[1]]
        fl.append([ekey[(tri[i], tri[(i + 1) % 3])] for i in range(3)])
    faces.append(fl)
FE = np.array([[[e for e, _ in fc] for fc in fl] for fl in faces]); FS = np.array([[[sg for _, sg in fc] for fc in fl] for fl in faces])
def charges(z):
    ph = np.angle(z)[FE]*FS; fa = np.angle(np.exp(1j*ph.sum(2)))      # кут кожної грані в (−π, π]
    return np.rint(fa.sum(1)/(2*np.pi)).astype(int)
cent = np.array([np.mean([unwrap(X[v], X[t[0]]) for v in t], 0) for t in tets])
def solid(u, v, w):
    u = u/np.linalg.norm(u, axis=-1, keepdims=True); v = v/np.linalg.norm(v, axis=-1, keepdims=True); w = w/np.linalg.norm(w, axis=-1, keepdims=True)
    return 2*np.arctan2(np.einsum("...i,...i", u, np.cross(v, w)), 1 + np.einsum("...i,...i", u, v) + np.einsum("...i,...i", v, w) + np.einsum("...i,...i", w, u))
c0 = np.array([L/2, L/2, L/2]); ev = np.array([1.0, 0, 0]) if AX == "x" else np.array([0, 0, 1.0])
i1 = int(np.argmin(np.linalg.norm(cent - (c0 - ev*d/2), axis=1))); i2 = int(np.argmin(np.linalg.norm(cent - (c0 + ev*d/2), axis=1)))
x1, x2 = cent[i1] % L, cent[i2] % L
nh = -ev          # струна Дірака йде вздовж −n̂ = +x: від x1 через x2 далі; за x2 струни ± взаємно гасяться → лишається відрізок x1–x2
Pa = X[f.tail]; Pb = Pa + ((X[f.head] - X[f.tail] + L/2) % L - L/2)   # глобальні координати без мінімального образу (шов лише слабким диполем)
def Acon(x, q):
    ra = Pa - x; rb = Pb - x
    return q*0.5*solid(np.broadcast_to(nh, ra.shape), ra, rb)
A = (Acon(x1, +1) + Acon(x2, -1)) if d > 0 else np.zeros(f.m)
s.S0 = float((np.abs(z)**2).sum()); s.m0 = s.S0/f.m
t = 0.0; hist = []
if os.path.exists(ckf):
    c = np.load(ckf); z = c["z"]; psi = c["psi"]; t = float(c["t"]); s.S0 = float(c["S0"]); s.m0 = s.S0/f.m; hist = json.loads(str(c["hist"]))
else:
    z = z*np.exp(1j*A)
    q = charges(z); hist.append(dict(t=0.0, nplus=int((q > 0).sum()), nminus=int((q < 0).sum()), tot=int(q.sum()), at=[cent[i].tolist() for i in np.flatnonzero(q)][:8]))
    print("старт", hist[-1], "посаджено в", x1, x2, flush=True)
mid = (Pa + Pb)/2 % L
def prof(z):
    """ρ нитки проти відстані середини нитки до найближчого монополя (поточні позиції)."""
    q = charges(z); pos = cent[q != 0] % L
    if len(pos) == 0: pos = np.array([x1, x2])
    dd = np.min([np.linalg.norm((mid - p + L/2) % L - L/2, axis=1) for p in pos], 0)
    b = np.round(dd*2)/2; rho = np.abs(z)**2; o = {}
    for v in np.unique(b):
        if v <= 6: o[f"{v:g}"] = [float(rho[b == v].mean()), int((b == v).sum())]
    return o, len(pos)
_E2 = np.ascontiguousarray(np.array(mod.E)); _S2 = np.ascontiguousarray(np.array(mod.S)); _QV = np.ascontiguousarray(mod.QV)
def Cmeas(z, psi):
    """(512) C = fc/dχ на живих вузлах (≤1 мертвої нитки |z|<0,3): штраф ε₀ за скручені петлі; ρ живих ниток; мертві нитки."""
    dchi = (1 + psi)/2; _, _, fc = Q._qforce(np.ascontiguousarray(z), _E2, _S2, _QV, dchi**2, dchi, float(mod.eps0), mod.d2, mod.a, f.m, f.n)
    A = np.abs(z); D = A < 0.3; vd = np.bincount(f.tail[D], None, n) + np.bincount(f.head[D], None, n); lv = (vd < 2) & (psi < 0) & (dchi > 0.02)
    W = psi > 0; _, Pq = mod.loop(z); cq = np.cos(np.angle(Pq)); qin = W[mod.QV].all(1); qout = (~W[mod.QV]).all(1); wn = W & (dchi > 0.02)
    extra = dict(nw=int(W.sum()), cos_in=float(cq[qin].mean()) if qin.any() else -2.0, cos_out=float(cq[qout].mean()) if qout.any() else -2.0,
                 C_in=float(fc[wn].sum()/dchi[wn].sum()) if wn.any() else -1.0)
    return dict(**extra, C=float(fc[lv].sum()/dchi[lv].sum()) if lv.any() else -1.0, rho_alive=float((A[~D]**2).mean()), dead=float(D.mean()), psimean=float(psi.mean()))
t0 = time.time(); ST = int(round(0.1/DT)); i = 0
planted = any("plant" in r for r in hist)
while t < T - 1e-9:
    if RB > 0 and not planted and t >= TP - 1e-9:
        q = charges(z); pos = cent[q != 0] % L
        if len(pos): dmin = np.min([np.linalg.norm((X - p + L/2) % L - L/2, axis=1) for p in pos], 0); c0 = int(np.argmax(dmin))
        else: c0 = int(np.argmin(np.linalg.norm(X - L/2, axis=1)))
        rr = np.linalg.norm((X - X[c0] + L/2) % L - L/2, axis=1); r_ = np.roots([1, 0, -1, -H]); psi = psi.copy(); psi[rr <= RB] = r_[np.isreal(r_)].real.max()
        planted = True; hist.append(dict(t=round(t, 2), plant=int(c0), nball=int((rr <= RB).sum()), dcharge=float(dmin[c0]) if len(pos) else -1.0)); print("посаджено", hist[-1], flush=True)
    z, psi = s.step(z, psi, DT); t += DT; i += 1
    if not np.isfinite(z).all(): hist.append(dict(t=round(t, 2), blowup=True)); break
    if i % ST == 0:
        q = charges(z); r = dict(t=round(t, 1), nplus=int((q > 0).sum()), nminus=int((q < 0).sum()), tot=int(q.sum()), rho=float((np.abs(z)**2).mean()), psimax=float(psi.max()), nw=int((psi > 0).sum()),
                                 at=[(cent[j] % L).round(2).tolist() + [int(q[j])] for j in np.flatnonzero(q)][:40]); hist.append(r)
        if i % (10*ST) == 0: r.update(Cmeas(z, psi))
        if i % (5*ST) == 0: print(r, f"{time.time()-t0:.0f}s", flush=True)
        if i % (10*ST) == 0 and int(round(t)) in (8, 11, 14, 17, 20): np.savez(f"{D}/{tag}_t{t:.0f}.npz", z=z, psi=psi)
        if i % (100*ST) == 0: np.savez(ckf, z=z, psi=psi, t=t, S0=s.S0, hist=json.dumps(hist))
pr, npos = prof(z)
np.savez(f"{D}/{tag}_end.npz", z=z, psi=psi); json.dump(dict(s0=s0, seed=seed, d=d, L=L, ac=ac, T=T, x1=x1.tolist(), x2=x2.tolist(), prof=pr, npos=npos, hist=hist), open(out, "w"))
if os.path.exists(ckf): os.remove(ckf)
print("готово", tag, f"{time.time()-t0:.0f}s")
