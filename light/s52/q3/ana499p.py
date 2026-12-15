"""Аналіз (499Ф): GEVP кореляцій C_ab(τ, p) → E_1, E_2, E_3 для k = 1, 2; середнє за зернами, похибка — розкид зерен.
Ефективна енергія: λ_n(τ, t0=0) → E = −ln λ / τ при τ = 1, 2 (на Lt ≤ 12 далі — відбиття cosh). Також E·L/(2π) і c = E/(2 sin(p/2))."""
import numpy as np, glob, sys, scipy.linalg as sl
D = sys.argv[1] if len(sys.argv) > 1 else "/mnt/project-files/model/s52/q3/runs_p"
def energies(C, Lt, tau):
    out = []
    for k in range(C.shape[-1]):
        c = C[..., k]; c = (c + c.conj().transpose(0, 2, 1))/2
        w, v = np.linalg.eigh(c[0]); V = v[:, w > w.max()*1e-3]
        cc = np.array([V.conj().T @ c[t] @ V for t in range(Lt)])
        e = sl.eigh(cc[tau], cc[0], eigvals_only=True)[::-1][:3].real
        out.append(-np.log(np.clip(e, 1e-12, None))/tau)
    return np.array(out)  # k × 3
R = {}
for f in sorted(glob.glob(D + "/ph_*.npz")):
    d = np.load(f); key = (int(d["L"]), float(d["beta"]), f.split("_")[-1][:-4])
    C = d["C"].mean(0); R.setdefault(key, []).append((energies(C, int(d["Lt"]), 1), energies(C, int(d["Lt"]), 2), float(d["P"].mean())))
print("L  β    старт n | τ  k  E1±       E2±       E3       E2/E1  E1/(2sin p/2)  E1·L/2π")
for key in sorted(R):
    L, b, st = key; v = R[key]
    for ti, tau in ((0, 1), (1, 2)):
        E = np.array([x[ti] for x in v])  # seeds × k × 3
        m = E.mean(0); s = E.std(0, ddof=1)/np.sqrt(len(E)) if len(E) > 1 else 0*m
        for k in (0, 1):
            p = 2*np.pi*(k + 1)/L
            print(f"{L:2d} {b:.2f} {st:4s} {len(v)} | {tau}  {k+1}  {m[k,0]:.3f}±{s[k,0]:.3f}  {m[k,1]:.3f}±{s[k,1]:.3f}  {m[k,2]:.3f}  {m[k,1]/m[k,0]:.3f}  {m[k,0]/(2*np.sin(p/2)):.3f}  {m[k,0]*L/(2*np.pi):.3f}")
