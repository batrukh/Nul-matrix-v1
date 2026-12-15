"""(566) карта місцевого β_q·ħ = √(K/U) для кожної 4-петлі зі знімка t20 (як c513/g520/g520.py), обидві конвенції U.
Вихід: map_s<seed>.npz: QV (вузли петлі), B (діагональ), Bu (однорідна мода), reg (0 світ, 1 Матриця, 2 рана, 3 інше), psq, pa."""
import sys, os, numpy as np
os.environ.setdefault("DELTA","0.0"); R0="/mnt/project-files/model/s52"; sys.path[:0]=[R0+"/r447",R0+"/r396",R0+"/r351",R0]
os.chdir("/mnt/project-files/model/s52/r351")
import fastpatch; fastpatch.install(); import rq351f as Q
mu=1.0; OUT="/mnt/project-files/model/s52/q3d/w566"
def prep(seed, ell=16.0):
    fn=f"/mnt/project-files/model/s52/c513/runs/H_ell16_tc0.01_s3.4_d0_a0.15_r{seed}_R0_L24_T20_t20.npz"
    os.environ["ELL"]=str(ell)
    s,f,mod,z0,psi0=Q.run(L=24, seed=seed, s0=3.4, h=0.36, ac=0.15, ell=ell, check=1)
    d=np.load(fn); z=d["z"]; psi=d["psi"]
    chi=((1+psi)/2)**2; l,P=mod.loop(z); aP=np.abs(P)+1e-12; pa=aP**0.75; cph=P.real/aP
    bb=float(np.mean(mod.beta)); Et=mod.eps0*np.mean([chi[mod.QV[:,j]] for j in range(mod.k)],0)
    K=(bb+Et)*pa; n=np.abs(z)**2+1e-12; acc=np.zeros(f.m); X=(bb*cph-Et*(1-cph))*pa
    for E in mod.E: acc+=np.bincount(E,X,f.m)
    U=mu/2+(15/64)*acc/n**2
    off=np.zeros(f.m)
    for j,E in enumerate(mod.E):
        off+=np.bincount(E,X*sum((1.0/n[E2]) for i,E2 in enumerate(mod.E) if i!=j),f.m)
    Uu=U-(9/64)*off/n
    Uq=np.mean([U[E] for E in mod.E],0); Uuq=np.mean([Uu[E] for E in mod.E],0)
    B=np.where(Uq>0,np.sqrt(np.clip(K,0,None)/np.where(Uq>0,Uq,1)),0.0)
    Bu=np.where(Uuq>0,np.sqrt(np.clip(K,0,None)/np.where(Uuq>0,Uuq,1)),0.0)
    psq=np.mean([psi[mod.QV[:,j]] for j in range(mod.k)],0); med=np.median(pa)
    reg=np.full(len(K),3,np.int8); reg[psq>0]=0; reg[(psq<0)&(pa>0.5*med)]=1; reg[(psq<0)&(pa<0.2*med)]=2
    np.savez_compressed(f"{OUT}/map_s{seed}.npz",QV=np.asarray(mod.QV,np.int32),B=B.astype(np.float32),Bu=Bu.astype(np.float32),reg=reg,psq=psq.astype(np.float32),pa=pa.astype(np.float32))
    print(seed,"loops",len(K),"reg",np.bincount(reg,minlength=4),"B med",[float(np.median(B[reg==k])) if (reg==k).any() else None for k in range(3)],
          "Bu med",[float(np.median(Bu[reg==k])) if (reg==k).any() else None for k in range(3)],flush=True)
for s in [int(x) for x in sys.argv[1:]]: prep(s)
