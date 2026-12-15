import sys; sys.path.insert(0,'/mnt/project-files/model/s52/q3e')
import numpy as np, ref500 as r
for lat in ("cubic","kuhn"):
    offs,P=r.cells(lat); ns=len(offs); nl=ns+1
    L,Lt=24,48
    K,G=r.greens(P,nl,L,Lt); N=len(K)
    dirs={"z":(0,np.array([0,0,1]))}
    if lat=="kuhn": dirs["d011"]=([i for i,o in enumerate(offs) if (o==[0,1,1]).all()][0],np.array([0,1,1]))
    for nm,(t,s) in dirs.items():
        V=[]
        for R in range(1,9):
            V.append(r.loopF(K,G,t,s,R,21,ns,N)-r.loopF(K,G,t,s,R,20,ns,N))
        V=np.array(V); Rs=np.arange(1,9)
        Fr=-(V[1:]-V[:-1])  # сила ~ -A(1/R -1/(R+1))
        A=-(V[1:]-V[:-1])/(1/Rs[1:]-1/Rs[:-1])
        print(lat,nm,"V",np.round(V,4)); print("  A(R)",np.round(A,4), " 1/4pi=",round(1/(4*np.pi),4))
