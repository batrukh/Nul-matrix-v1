import sys,os; os.environ["NB"]="0"; os.environ.setdefault("DELTA","1e-6")
sys.path[:0]=["/mnt/project-files/model/s52/r351","/mnt/project-files/model/s52"]
import numpy as np
import rq351f as Q, fabgen as G
for L in (3,4,5):
    f=G.FabricG(L,"tet"); QV=Q.quads(f)
    # build loop-edge signed incidence via same route as MQ loops
    mod=Q.MQ(f,QV,0.0,1.0,0.3,1.0,2.13); mod.links()
    E=np.array(mod.E); S=np.array(mod.S)   # shape (k, nloops)?
    nq=E.shape[1] if E.shape[0]<=4 else E.shape[0]
    if E.shape[0]>4: E=E.T; S=S.T
    B=np.zeros((E.shape[1],f.m))
    for j in range(E.shape[0]):
        np.add.at(B,(np.arange(E.shape[1]),E[j]),np.where(S[j]>0,1,-1))
    r=np.linalg.matrix_rank(B)
    P=G.local_P(f); d=np.asarray((P!=0).sum(1)).ravel()
    print("L",L,"V",f.n,"E",f.m,"loops",B.shape[0],"rank",r,"E-V+1",f.m-f.n+1,"deg",set(f.deg.tolist()) if hasattr(f.deg,'tolist') else f.deg, flush=True)
