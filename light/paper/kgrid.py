# kappa(n) on the upper hemisphere of the hidden cubic frame, Lambert equal-area polar grid
import numpy as np, sys
sys.path.insert(0,'/mnt/project-files/model/s52/r506'); from disp506 import modes
C=0.5*(np.eye(3)+np.ones((3,3))); w,v=np.linalg.eigh(C); A=v@np.diag(w**-0.5)@v.T; Ch=v@np.diag(w**0.5)@v.T
def u(x): x=np.array(x,float); return x/np.linalg.norm(x)
R=np.array([u(Ch@[-1,1,1]),u(Ch@[1,-1,1]),u(Ch@[1,1,-1])])
q=0.02
def kap(nh):
    n=R.T@u(nh); m=modes("kuhn",A@(q*n)); return (m[2]-m[1])/((m[2]+m[1])/2)/q**2
rho=np.linspace(0,np.sqrt(2),41); phi=np.linspace(0,2*np.pi,145)
K=np.zeros((41,145))
for i,r in enumerate(rho):
    t=2*np.arcsin(min(r/2*np.sqrt(2)/np.sqrt(2)*1.0, 1))  # placeholder replaced below
for i,r in enumerate(rho):
    theta=2*np.arcsin(r/2)   # Lambert: r = 2 sin(theta/2), r<=sqrt2 -> theta<=90deg
    for j,p in enumerate(phi):
        K[i,j]=kap([np.sin(theta)*np.cos(p),np.sin(theta)*np.sin(p),np.cos(theta)])
np.savez('/mnt/project-files/paper/light/figs/kgrid.npz',rho=rho,phi=phi,K=K,q=q)
print("done",K.min(),K.max())
