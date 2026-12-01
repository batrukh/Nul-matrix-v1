import sys,os; os.environ["NB"]="0"; os.environ.setdefault("DELTA","1e-6")
sys.path[:0]=["/mnt/project-files/model/s52"]
import numpy as np, fabgen as G
f=G.FabricG(4,"tet"); L=4
ijk=np.array(f.ijk); d=(ijk[f.head]-ijk[f.tail]+L//2)%L-L//2
u=np.unique(np.vstack([d,-d]),axis=0); print(u, len(u)); M=(u[:,:,None]*u[:,None,:]).sum(0); print(M, np.linalg.eigvalsh(M))
