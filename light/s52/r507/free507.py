import sys, numpy as np, itertools, glob, scipy.linalg as sl
sys.path.insert(0,'/mnt/project-files/model/s52/q3e'); sys.path.insert(0,'/mnt/project-files/model/s52/q3')
import ref500 as r
from scipy.optimize import brentq
offs,P=r.cells("kuhn"); ns=len(offs); nl=ns+1; nsp=18
def Cfree(L,Lt,j):
    C=np.zeros((Lt,nsp,nsp),complex)
    for m in range(Lt):
        k=np.array([[0,0,2*np.pi*j/L,2*np.pi*m/Lt]]); M=r.Mk(P,nl,k)[0]
        A=M.conj().T@M; G=np.linalg.pinv(A,rcond=1e-9,hermitian=True); S=(M@G@M.conj().T)[:nsp,:nsp]
        for t in range(Lt): C[t]+=np.exp(1j*k[0,3]*t)*S/Lt
    return C
def coshE(lam,T,tau):
    if lam<=0 or lam>=1: return np.nan
    return brentq(lambda E: np.cosh(E*(T/2-tau))/np.cosh(E*T/2)-lam,1e-6,20)
def en(c,L,tau,t0=0,nev=3):
    c=(c+c.conj().transpose(0,2,1))/2
    w,v=np.linalg.eigh(c[t0]); V=v[:,w>w.max()*1e-3]; cc=np.array([V.conj().T@c[t]@V for t in range(L)])
    e=sl.eigh(cc[tau],cc[t0],eigvals_only=True)[::-1][:nev].real
    return [coshE(x,L,tau-t0) if t0==0 else np.nan for x in e] if t0==0 else [-np.log(x)/(tau-t0) if x>0 else np.nan for x in e]
for L in (8,10,12):
    for j in (1,2):
        C=Cfree(L,L,j)
        r_=[]
        for tau in (1,2,3,4):
            if tau>=L//2: continue
            e=en(C,L,tau); r_.append(f"τ{tau}: E1 {e[0]:.4f} E2/E1 {e[1]/e[0]:.3f}")
        print(f"FREE L{L} k{j}:", " | ".join(r_))
