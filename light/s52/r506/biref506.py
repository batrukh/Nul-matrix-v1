import numpy as np, sys
sys.path.insert(0,'.'); from aniso506 import ph, A
q=0.05
def b(n): a,c=ph("kuhn",q*n); return (c-a)/((a+c)/2)/q**2
Ai=np.linalg.inv(A)
for nm,d in [("cube z",[0,0,1]),("cube (111)",[1,1,1]),("cube (110)",[1,1,0]),("cube (1-10)",[1,-1,0]),("cube (11-2)",[1,1,-2]),("cube (01-1)... link 011",[0,1,1])]:
    n=Ai@np.array(d,float); n/=np.linalg.norm(n); print(f"{nm:>22}: biref/q^2 = {b(n):.5f}")
rng=np.random.default_rng(2); D=rng.standard_normal((3000,3)); D/=np.linalg.norm(D,axis=1)[:,None]
v=np.array([b(n) for n in D]); print("max",v.max(),"=1/",1/v.max()," mean",v.mean()," frac<1e-3",(v<1e-3).mean())
nmax=D[v.argmax()]; print("max dir (cube coords)",np.round(A@nmax/np.abs(A@nmax).max(),3))
