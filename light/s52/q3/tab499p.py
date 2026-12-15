"""(499Ф) Підсумкова таблиця: E1, E2 (GEVP, поправка cosh) при τ = 3 для k = 1 і τ = 2 для k = 2 (сигнал k 2 гасне швидше), проти вільного ґраткового фотона 2 sin(p/2); середнє ± похибка за 8 зернами."""
import numpy as np, glob, scipy.linalg as sl
from scipy.optimize import brentq
def coshE(lam,T,tau):
    if lam<=0 or lam>=1: return np.nan
    return brentq(lambda E: np.cosh(E*(T/2-tau))/np.cosh(E*T/2)-lam,1e-6,20)
def en(C,L,k,tau):
    c=C[...,k]; c=(c+c.conj().transpose(0,2,1))/2
    w,v=np.linalg.eigh(c[0]); V=v[:,w>w.max()*1e-3]; cc=np.array([V.conj().T@c[t]@V for t in range(L)])
    e=sl.eigh(cc[tau],cc[0],eigvals_only=True)[::-1][:3].real; return [coshE(x,L,tau) for x in e]
print("L  β    | k1: E1±σ  E2/E1  E1/free | k2: E1±σ  E2/E1  E1/free | E3(k1)")
for L in (8,10,12):
  for b in (0.6,0.8,1.0):
    fs=sorted(glob.glob(f"runs_p/ph_L{L}_T{L}_b{b:.3f}_*cold.npz")); out=[]
    for f in fs:
        C=np.load(f)["C"].mean(0); out.append(en(C,L,0,3)+en(C,L,1,2))
    o=np.array(out); m=np.nanmean(o,0); s=np.nanstd(o,0)/np.sqrt(len(o))
    f1=2*np.sin(np.pi/L); f2=2*np.sin(2*np.pi/L)
    print(f"{L:2d} {b:.1f}  | {m[0]:.3f}±{s[0]:.3f} {m[1]/m[0]:.3f} {m[0]/f1:.3f} | {m[3]:.3f}±{s[3]:.3f} {m[4]/m[3]:.3f} {m[3]/f2:.3f} | {m[2]:.2f}   n={len(o)}")
