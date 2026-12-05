import numpy as np
from scipy.optimize import curve_fit
D={0.36:{12:2.6142,16:2.7074,20:2.7569,24:2.7865,32:2.8183,40:2.8341},
   0.30:{12:2.5707,16:2.6472,20:2.6844,24:2.7053,32:2.7266,40:2.7367}}
th={0.36:2.86419,0.30:2.75487}
f=lambda L,a,C,p:a-C/L**p
for h,d in D.items():
  print("h",h,"derived",th[h])
  for Lmin in (12,16,20,24):
    L=np.array([k for k in d if k>=Lmin],float); y=np.array([d[int(k)] for k in L])
    out=[]
    if len(L)>=4:
      p,c=curve_fit(f,L,y,p0=(2.85,20,2),maxfev=20000); e=np.sqrt(np.diag(c)); out.append(f"free a={p[0]:.4f}±{e[0]:.4f} p={p[2]:.2f}±{e[2]:.2f}")
    p2,c2=curve_fit(lambda L,a,C:a-C/L**2,L,y); out.append(f"p2 a={p2[0]:.4f}")
    # p=2 plus 1/L^4 correction
    if len(L)>=3:
      p4,_=curve_fit(lambda L,a,C,D:a-C/L**2+D/L**4,L,y); out.append(f"p2+L^-4 a={p4[0]:.4f}")
    print(" Lmin",Lmin,"; ".join(out))
