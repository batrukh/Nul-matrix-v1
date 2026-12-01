"""(491Г) Блохівська редукція якобіана однорідного стану (той самий оператор, що в r453/eig453n.py:
радіально-ψ сектор, похідна за напрямком). Для хвильового вектора k: 16 базисних векторів
(cos/sin × 7 типів ниток + вузол), J на них, проєкція назад; нев'язка перевіряє трансляційну інваріантність.
python3 bloch491.py s0 h L  -> bloch_s{s0}_h{h}_L{L}.json"""
import sys, json, time, itertools, numpy as np
R="/mnt/project-files/model/s52"; sys.path[:0]=[R+"/r447",R+"/r396",R+"/r351",R]
import fastpatch; fastpatch.install()
import rq351f as Q
s0=float(sys.argv[1]); h=float(sys.argv[2]); L=int(sys.argv[3])
s,f,mod,z,psi=Q.run(L=L,seed=1,s0=s0,h=h,ac=0.0,n=100,check=1)
r_=np.roots([1,0,-1,-h]); psiM=r_[np.isreal(r_)].real.min(); A=np.sqrt(s0)
s.S0=s0*f.m; s.m0=s0; m,n=f.m,f.n
def Fr(x):
    dz,dp=s.F((A+x[:m])+0j, psiM+x[m:]); return np.concatenate([dz.real,dp])
e=1e-6
def mv(v): return (Fr(e*v)-Fr(-e*v))/(2*e)
d=np.asarray(f.disp(),float)
can=np.where((d[:,[0]]>0)|((d[:,[0]]==0)&(d[:,[1]]>0))|((d[:,[0]]==0)&(d[:,[1]]==0)&(d[:,[2]]>0)),d,-d)
keys=sorted(set(map(tuple,can.astype(int)))); typ=np.array([keys.index(tuple(c)) for c in can.astype(int)])
assert len(keys)==7, keys
rl=f.ijk[np.arange(m)%n]+d/2.0; rn=f.ijk.astype(float)  # disp() = вихідний U типу (до flip), нитка e = t*n + i
def basis(kv):
    B=[]
    for fn in (np.cos,np.sin):
        for t in range(7):
            v=np.zeros(m+n); sel=typ==t; v[:m][sel]=fn(rl[sel]@kv); B.append(v)
        v=np.zeros(m+n); v[m:]=fn(rn@kv); B.append(v)
    return np.array(B).T
out=[]; t0=time.time()
for kk in [(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,-1,0),(1,0,1),(1,0,-1),(0,1,1),(0,1,-1),(1,1,1),(1,1,-1),(1,-1,1),(-1,1,1),(2,0,0),(0,0,0)]:
    kv=2*np.pi*np.array(kk,float)/L; B=basis(kv); keep=np.linalg.norm(B,axis=0)>1e-9; B=B[:,keep]
    JB=np.column_stack([mv(B[:,j]) for j in range(B.shape[1])])
    C,res,rk,sv=np.linalg.lstsq(B,JB,rcond=None); resid=float(np.linalg.norm(JB-B@C)/np.linalg.norm(JB))
    ev=np.linalg.eigvals(C); out.append(dict(k=kk,lmax=float(ev.real.max()),resid=resid))
best=max(out,key=lambda o:o["lmax"])
res=dict(s0=s0,h=h,L=L,lmax=best["lmax"],kbest=best["k"],maxresid=max(o["resid"] for o in out),sec=round(time.time()-t0,1),ks=out)
print(json.dumps(res)); json.dump(res,open(f"bloch_s{s0:g}_h{h:g}_L{L}.json","w"))
