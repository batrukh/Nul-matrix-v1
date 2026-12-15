"""(566) Компактна U(1) на Куні L24 × Lt з МІСЦЕВИМ β петлі зі знімка моделі (map_s<seed>.npz, prep566.py):
β_q = B_q/ħ (B = √(K/U), конв. diag або uni); часовий плакет нитки e — середнє β петель, що містять e (локально ізотропно).
Вимір: ⟨cos θ_q⟩ просторових петель окремо за областями reg (0 світ, 1 Матриця, 2 рана, 3 інше) + середнє β області.
Виклик: python mc566.py seed conv hb Lt start nth nme
"""
import sys, os, time, json, numpy as np
sys.path.insert(0,'/mnt/project-files/model/s52/q3'); sys.path.insert(0,'/mnt/project-files/model/s52/q3d')
import mc499 as M, mc564 as W
D="/mnt/project-files/model/s52/q3d/w566"; OUT=D+"/runs"
def main():
    seed,conv,hb,Lt,start,nth,nme=int(sys.argv[1]),sys.argv[2],float(sys.argv[3]),int(sys.argv[4]),sys.argv[5],int(sys.argv[6]),int(sys.argv[7])
    os.makedirs(OUT+"/ck",exist_ok=True); tag=f"w_s{seed}_{conv}_hb{hb:.3f}_T{Lt}_{start}"; ck=f"{OUT}/ck/{tag}.npz"
    if os.path.exists(f"{OUT}/{tag}.json"): print("done",tag); return
    L=24; g=M.build("kuhn",L,Lt); n,m=g["n"],g["m"]; nq=18*n
    mp=np.load(f"{D}/map_s{seed}.npz"); idx=np.load(f"{D}/idx_mc_to_map.npy")
    Bq=(mp["B"] if conv=="diag" else mp["Bu"])[idx].astype(float)/hb; reg=mp["reg"][idx]
    # β ланок: середнє β петель, що містять нитку (шар t=0)
    qE=g["PL"][:nq]%m; s=np.zeros(m); c=np.zeros(m)
    for j in range(4): s+=np.bincount(qE[:,j],Bq,m); c+=np.bincount(qE[:,j],None,m)
    be=s/np.maximum(c,1)
    bw=np.empty(len(g["PL"])); bw[:Lt*nq]=np.tile(Bq,Lt); bw[Lt*nq:]=np.tile(be,Lt)
    PL,PS=g["PL"],g["PS"]; args=(PL,PS,bw,g["ptr"],g["cp"],g["cj"])
    np.random.seed(seed*100+7); W.nb_seed(seed*100+7)
    if os.path.exists(ck):
        d=np.load(ck); th=d["th"]; it=int(d["it"]); acc=d["acc"]; nacc=int(d["nacc"]); delta=float(d["delta"]); W.nb_seed(seed*100+7+1000*it)
    else:
        th=np.zeros(g["NL"]) if start=="cold" else np.random.uniform(-np.pi,np.pi,g["NL"]); it=0; acc=np.zeros(4*2); nacc=0; delta=1.0
    PLs=PL[:Lt*nq].reshape(Lt,nq,4); PSs=PS[:Lt*nq].reshape(Lt,nq,4); cnt=np.bincount(reg,minlength=4).astype(float)
    t0=time.time()
    while it<nth+nme:
        a=W.sweep(th,*args,2,1,delta); it+=1
        if it<=nth and it%20==0: delta=min(np.pi,delta*(1.1 if a>0.5 else 0.9))
        if it>nth and it%5==0:
            cq=np.cos((th[PLs]*PSs).sum(-1)).mean(0)
            pr=np.bincount(reg,cq,4)/np.maximum(cnt,1); acc[:4]+=pr; acc[4:]+=pr**2; nacc+=1
        if it%50==0:
            np.savez(ck+".tmp.npz",th=th,it=it,acc=acc,nacc=nacc,delta=delta); os.replace(ck+".tmp.npz",ck)
    mean=acc[:4]/nacc; sd=np.sqrt(np.maximum(acc[4:]/nacc-mean**2,0))
    breg=[float(np.mean(Bq[reg==k])) if (reg==k).any() else None for k in range(4)]
    bmed=[float(np.median(Bq[reg==k])) if (reg==k).any() else None for k in range(4)]
    res=dict(seed=seed,conv=conv,hb=hb,Lt=Lt,start=start,nth=nth,nme=nme,P=mean.tolist(),Psd=sd.tolist(),nloops=cnt.tolist(),beta_mean=breg,beta_med=bmed,sec=round(time.time()-t0,1))
    json.dump(res,open(f"{OUT}/{tag}.json","w")); 
    if os.path.exists(ck): os.remove(ck)
    print(tag,"P світ/М/рана/ін",np.round(mean,3).tolist(),"β мед",[round(x,3) if x else x for x in bmed],"sec",res["sec"],flush=True)
if __name__=="__main__": main()
