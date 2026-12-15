# (562) fully symbolic direction d=(d1,d2,d3): O(t^4) photon dispersion of the free Kuhn photon, exact
import sys, sympy as sp, itertools, time
sys.path.insert(0,'/mnt/project-files/model/s52/q3e'); import ref500 as r
offs,P=r.cells("kuhn"); ns=len(offs); Ps=[c for c in P if all(i<ns for i,_,_ in c)]
t,lam,b=sp.symbols('t lambda b',real=True); d=sp.symbols('d1:4',real=True)
T0=time.time()
Bs=[sp.zeros(ns,ns) for _ in range(5)]
for cell in Ps:
    for (i,s,sg),(j,s2,sg2) in itertools.product(cell,cell):
        ph=sum(d[m]*(s2[m]-s[m]) for m in range(3))
        for n in range(5): Bs[n][i,j]+=sg*sg2*(sp.I*ph)**n/sp.factorial(n)
B0=Bs[0]
Kb=sp.GramSchmidt(B0.nullspace(),True); Rb=sp.GramSchmidt(B0.columnspace(),True)
Kp=sp.Matrix.hstack(*Kb); Rp=sp.Matrix.hstack(*Rb)
V=sum((Bs[n]*t**n for n in range(1,5)),sp.zeros(ns,ns))
A=Kp.H*V*Kp; C=Rp.H*V*Kp; D0=Rp.H*B0*Rp; R0=D0.inv()
X=Rp.H*V*Rp-lam*sp.eye(D0.shape[0])
Dinv=R0-R0*X*R0+R0*X*R0*X*R0
s=sp.symbols('s')
def trunc(e): return sp.expand(sp.expand(e).subs({t:s*t,lam:s**2*lam})).series(s,0,5).removeO().subs(s,1) if False else sp.expand(e)
H=A-lam*sp.eye(3)-C.H*Dinv*C
H=H.applyfunc(lambda e: sp.expand(e))
# keep only orders up to t^4 with lam~t^2
def cut(e):
    e=sp.expand(e.subs({t:s*t,lam:s**2*lam}))
    return sp.expand(sum(e.coeff(s,k) for k in range(5)))
H=H.applyfunc(cut); print("Heff built",round(time.time()-T0),"s",flush=True)
Q2=sum(x**2 for x in d)+d[0]*d[1]+d[1]*d[2]+d[0]*d[2]
det=sp.expand(H.det(method='berkowitz'))
ex=sp.expand(det.subs(lam,Q2*t**2+b*t**4))
# leading power of t
pt=sp.Poly(ex,t); pw=sorted(set(m[0] for m in pt.monoms())); print("powers",pw[:4],flush=True)
for p in pw[:3]:
    c=sp.expand(pt.coeff_monomial(t**p)); print("t^%d coeff zero?"%p, c==0, flush=True)
    if c!=0 and c.has(b): eqb=c; break
print("b-equation found at t^%d"%p,flush=True)
x=[(d[1]+d[2])**2/2,(d[0]+d[2])**2/2,(d[0]+d[1])**2/2]
S2=x[0]*x[1]+x[1]*x[2]+x[2]*x[0]; S3=x[0]*x[1]*x[2]
pred=sp.expand((b+(Q2**2-S2)/24)**2-(S2**2-3*Q2*S3)/576)
q=sp.cancel(eqb/pred); print("ratio exact/pred:",sp.factor(q),flush=True)
print("done",round(time.time()-T0),"s")
