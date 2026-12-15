"""(564) вільний корелятор 18 петльових операторів з вагами класів A/B (β_A=2/(1+r), β_B=rβ_A, часові 1) — як free507.Cfree."""
import sys, numpy as np
sys.path.insert(0,'/mnt/project-files/model/s52/q3e'); sys.path.insert(0,'/mnt/project-files/model/s52/r507')
import ref500 as R
from free507 import en
offs,P=R.cells("kuhn"); ns=len(offs); nl=ns+1; nsp=18
W=np.ones(len(P))
for c,cell in enumerate(P):
    ids=sorted(i for i,_,_ in cell)
    if all(i<ns for i in ids): W[c]=-1 if ids==[0,1,3,6] else -2
assert (W[:nsp]<0).all() and (W[nsp:]>0).all() and (W==-1).sum()==6
def Cfree(L,Lt,j,r=1.0):
    w=np.where(W==-1,2/(1+r),np.where(W==-2,2*r/(1+r),1.0))
    C=np.zeros((Lt,nsp,nsp),complex)
    for m in range(Lt):
        k=np.array([[0,0,2*np.pi*j/L,2*np.pi*m/Lt]]); M=R.Mk(P,nl,k)[0]
        A=M.conj().T@(w[:,None]*M); G=np.linalg.pinv(A,rcond=1e-9,hermitian=True); S=(M@G@M.conj().T)[:nsp,:nsp]
        for t in range(Lt): C[t]+=np.exp(1j*k[0,3]*t)*S/Lt
    return C
if __name__=="__main__":
    import free507 as F
    for r in (1.0,1.25,1.5):
        for j,tau in ((1,3),(2,2)):
            e=en(Cfree(12,12,j,r),12,tau); print(f"r{r} L12 k{j} τ{tau}: E1 {e[0]:.4f} E2/E1 {e[1]/e[0]:.4f}")
    e0=en(F.Cfree(12,12,1),12,3); print("free507 r1 k1:",round(e0[0],4),round(e0[1]/e0[0],4))
