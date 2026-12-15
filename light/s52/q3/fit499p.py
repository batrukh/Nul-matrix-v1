"""(499Ф) Підгонка (з поправкою cosh на періодичний час) дисперсії E² = m² + c²·p̂², p̂ = 2 sin(p/2), за всіма (L, k) при τ = 2 (ефективна енергія GEVP), окремо для β; похибка — бутстреп за зернами."""
import numpy as np, glob, sys
sys.argv = [sys.argv[0]]; import importlib.util
spec = importlib.util.spec_from_file_location("a", "/mnt/project-files/model/s52/q3/ana499p.py")
import scipy.linalg as sl
def energies(C, Lt, tau):
    out = []
    for k in range(C.shape[-1]):
        c = C[..., k]; c = (c + c.conj().transpose(0, 2, 1))/2
        w, v = np.linalg.eigh(c[0]); V = v[:, w > w.max()*1e-3]
        cc = np.array([V.conj().T @ c[t] @ V for t in range(Lt)])
        e = sl.eigh(cc[tau], cc[0], eigvals_only=True)[::-1][:2].real
        out.append([coshE(x, Lt, tau) for x in e])
    return np.array(out)
TAU = int(__import__("os").environ.get("TAU", "2")); LMIN = int(__import__("os").environ.get("LMIN", "8"))
from scipy.optimize import brentq
def coshE(lam, T, tau):
    """Енергія з λ(τ) = cosh(E(T/2−τ))/cosh(E·T/2) (періодичний час, t0 = 0)."""
    if lam <= 0 or lam >= 1: return np.nan
    return brentq(lambda E: np.cosh(E*(T/2 - tau))/np.cosh(E*T/2) - lam, 1e-6, 20)
D = {}
for f in glob.glob("/mnt/project-files/model/s52/q3/runs_p/ph_*cold.npz"):
    d = np.load(f); L = int(d["L"]); b = float(d["beta"])
    if L < LMIN: continue
    D.setdefault(b, {}).setdefault(L, []).append(energies(d["C"].mean(0), int(d["Lt"]), TAU)[:, 0])
rng = np.random.default_rng(1)
for b in sorted(D):
    def fit(sample):
        X, Y = [], []
        for L, E in sample.items():
            for k in (1, 2): X.append((2*np.sin(np.pi*k/L))**2); Y.append(E[k-1]**2)
        A = np.c_[np.ones(len(X)), X]; s = np.linalg.lstsq(A, Y, rcond=None)[0]; return s
    base = fit({L: np.mean(v, 0) for L, v in D[b].items()})
    bs = np.array([fit({L: np.mean(np.array(v)[rng.integers(0, len(v), len(v))], 0) for L, v in D[b].items()}) for _ in range(400)])
    print(f"β {b:.1f}: m² = {base[0]:.3f} ± {bs[:,0].std():.3f}, c = {np.sqrt(base[1]):.3f} ± {np.sqrt(bs[:,1]).std():.3f}  (L {sorted(D[b])}, k 1–2, τ {TAU})")
