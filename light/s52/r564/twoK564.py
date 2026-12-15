import sys,numpy as np
sys.path.insert(0,'/mnt/project-files/model/s52/q3e'); import ref500 as r
offs,P=r.cells('kuhn'); ns=len(offs)
Ps=[c for c in P if all(i<ns for i,_,_ in c)]
A=[c for c in Ps if sorted(i for i,_,_ in c)==[0,1,3,6]]
C=0.5*(np.eye(3)+np.ones((3,3)))
def B(k,rB):
    M=np.zeros((ns,ns),complex)
    for c in Ps:
        w=1.0 if sorted(i for i,_,_ in c)==[0,1,3,6] else rB
        v=np.zeros(ns,complex)
        for i,s,sg in c: v[i]+=sg*np.exp(1j*np.dot(k,np.array(s[:3])))
        M+=w*np.outer(v.conj(),v)
    return M
def kap(d,rB,t=0.01):
    d=np.array(d,float); k=t*d; q2=k@C@k
    e=np.sort(np.linalg.eigvalsh(B(k,rB)))[1:3]  # skip gauge
    w=np.sqrt(e); return (w[1]-w[0])/w.mean()/q2, e.mean()/q2
print(len(A))
for rB in [0.5,0.75,1.0,1.25,1.5,2.0]:
    k1,s1=kap([0,0,1],rB); k2,_=kap([1,1,-3],rB); k3,_=kap([0.3,0.7,1.9],rB); k4,s4=kap([1,1,1],rB)
    print(rB, round(k1*96,4), f"{k2:.1e}", round(k3,5), round(s1,4), round(s4,4))
rng=np.random.default_rng(1); mx=0
for rB in [1/3,0.6,1.3,1.5]:
    dev=0
    for _ in range(20):
        d=rng.normal(size=3); a,_=kap(d,rB); b,_=kap(d,1.0)
        dev=max(dev,abs(a-b*(3*rB-1)/(rB+1)))
    print('r',rB,'maxdev',dev)
