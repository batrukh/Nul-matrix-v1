import numpy as np, sys
sys.path.insert(0,'.'); from disp506 import modes
C = 0.5*(np.eye(3)+np.ones((3,3)))
w,v = np.linalg.eigh(C); A = v@np.diag(w**-0.5)@v.T   # k = A q -> k^T C k = |q|^2
def ph(lat,q):  # two photon branches in natural coords
    k = A@q if lat=="kuhn" else q
    m = modes(lat,k); return m[1],m[2]
print("== (499F) check: Kun, momentum along cube z, p=2pi/L, 4pi/L")
for L in (8,10,12):
    for j in (1,2):
        p=2*np.pi*j/L; a,b=modes("kuhn",[0,0,p])[1:3]
        print(f"L{L} k{j}: w1={a:.4f} w2={b:.4f} split={(b-a)/a*100:.2f}%  2sin(p/2)={2*np.sin(p/2):.4f}")
rng=np.random.default_rng(1); dirs=rng.standard_normal((400,3)); dirs/=np.linalg.norm(dirs,axis=1)[:,None]
for lat in ("cubic","kuhn"):
    print("==",lat)
    for q in (0.05,0.1,0.2,0.4):
        c=[];s=[]
        for n in dirs:
            a,b=ph(lat,q*n); c.append((a+b)/2/q); s.append((b-a)/((a+b)/2))
        c=np.array(c); s=np.array(s)
        print(f"q={q}: c min {c.min():.6f} max {c.max():.6f}  (1-c) range/q^2 = {(1-c.min())/q**2:.4f},{(1-c.max())/q**2:.4f}; biref max {s.max():.2e}  /q^2={s.max()/q**2:.4f} /q^3={s.max()/q**3:.4f} /q^4={s.max()/q**4:.4f}")
