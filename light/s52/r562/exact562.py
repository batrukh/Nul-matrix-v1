# (562) exact O(t^4) expansion of the free Kuhn photon, k = t*d (d integer, cube coords), via Schur complement
import sys, sympy as sp, itertools
sys.path.insert(0,'/mnt/project-files/model/s52/q3e'); import ref500 as r
offs,P=r.cells("kuhn"); ns=len(offs); Ps=[c for c in P if all(i<ns for i,_,_ in c)]
t,lam=sp.symbols('t lambda',real=True)
N=4
def taylorB(d):
    Bs=[sp.zeros(ns,ns) for _ in range(N+1)]
    for cell in Ps:
        for (i,s,sg),(j,s2,sg2) in itertools.product(cell,cell):
            ph=sum(d[m]*(s2[m]-s[m]) for m in range(3))   # conj(M_ci) M_cj -> exp(i t ph)
            for n in range(N+1):
                Bs[n][i,j]+=sg*sg2*(sp.I*ph)**n/sp.factorial(n)
    return Bs
def photon(d):
    Bs=taylorB(d); B0=Bs[0]
    ker=B0.nullspace(); K=sp.Matrix.hstack(*[v for v in ker]); K=sp.Matrix(sp.GramSchmidt([K[:,i] for i in range(K.shape[1])],True)).reshape(K.shape[1],ns).T if False else K
    # orthonormal bases of kernel and range (exact)
    Kb=sp.GramSchmidt([K[:,i] for i in range(K.shape[1])],True)
    Rg=B0.columnspace(); Rb=sp.GramSchmidt(Rg,True)
    Kp=sp.Matrix.hstack(*Kb); Rp=sp.Matrix.hstack(*Rb)
    B=sum((Bs[n]*t**n for n in range(N+1)),sp.zeros(ns,ns))
    A=sp.simplify(Kp.H*B*Kp); C=Rp.H*B*Kp; D0=sp.simplify(Rp.H*B0*Rp)
    X=sp.expand(Rp.H*(B-B0)*Rp)-lam*sp.eye(D0.shape[0])
    R0=D0.inv()
    Dinv=R0-R0*X*R0+R0*X*R0*X*R0
    Heff=A-lam*sp.eye(A.shape[0])-C.H*Dinv*C
    # truncate: assign weight t^1, lam ~ t^2
    s=sp.symbols('s')
    Heff=Heff.applyfunc(lambda e: sp.series(sp.expand(e.subs({t:s*t,lam:s**2*lam})),s,0,5).removeO().subs(s,1))
    return Heff
if __name__=="__main__":
    d=tuple(int(x) for x in sys.argv[1:4]) if len(sys.argv)>3 else (0,0,1)
    H=photon(d)
    det=sp.expand(H.det())
    print("d =",d)
    # solve det=0 for lam = a t^2 + b t^4 perturbatively
    a,b=sp.symbols('a b')
    s=sp.symbols('s')
    ex=sp.expand(det.subs(lam,a*t**2+b*t**4))
    # leading order
    poly=sp.Poly(ex,t)
    lo=min(m[0] for m in poly.monoms())
    c_lo=sp.factor(poly.coeff_monomial(t**lo))
    print("leading-order equation in a:",c_lo)
    sols=[]
    for av in sp.solve(c_lo,a):
        if av==0: continue
        nxt=sp.expand(ex.subs(a,av))
        p2=sp.Poly(nxt,t); lo2=min(m[0] for m in p2.monoms())
        eqb=sp.factor(p2.coeff_monomial(t**lo2)); bs=sp.solve(eqb,b)
        print(" a =",av," next equation:",eqb," b =",bs)
