import numpy as np, matplotlib
matplotlib.use('pdf'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.size':8,'font.family':'serif','mathtext.fontset':'cm','pdf.fonttype':42})
d=np.load('/mnt/project-files/paper/light/figs/kgrid.npz'); rho,phi,K=d['rho'],d['phi'],d['K']
# check against the closed form
th=2*np.arcsin(rho/2); n=np.stack([np.outer(np.sin(th),np.cos(phi)),np.outer(np.sin(th),np.sin(phi)),np.outer(np.cos(th),np.ones_like(phi))])**2
s2=n[0]*n[1]+n[1]*n[2]+n[2]*n[0]; s3=n[0]*n[1]*n[2]; F=np.sqrt(np.clip(s2**2-3*s3,0,None))/24
print('max |K-formula| =',np.abs(K-F).max())
cmap=LinearSegmentedColormap.from_list('blue',['#ffffff','#cce3fd','#84b9f3','#338ced','#2370cd','#0f4a96','#0e3d7e'])
fig=plt.figure(figsize=(3.4,3.0)); ax=fig.add_axes([0.04,0.04,0.74,0.9],projection='polar')
P,Rr=np.meshgrid(phi,rho)
m=ax.pcolormesh(P,Rr,K*1e3,cmap=cmap,shading='gouraud',vmin=0,vmax=10.5,rasterized=False)
ax.contour(P,Rr,K*1e3,levels=[1,3,5,7,9],colors='#191919',linewidths=0.3)
ax.set_ylim(0,np.sqrt(2)); ax.set_yticks([]); ax.set_xticks([]); ax.grid(False)
def mark(t,p,lab,sym,off=(0,0)):
    r=2*np.sin(np.radians(t)/2); ax.plot([np.radians(p)],[r],sym,ms=5,mfc='white' if sym!='kx' else None,mec='#191919',mew=0.8,clip_on=False)
    if lab: ax.annotate(lab,(np.radians(p),r),xytext=off,textcoords='offset points',fontsize=6.5,ha='center')
mark(0,0,'$Z$','ks',(9,-2))
for p,l in ((0,'$X$'),(90,'$Y$'),(180,''),(270,'')): mark(90,p,l,'ks',(12,-3) if p==0 else (9,2))
for p in (45,135,225,315): mark(54.7356,p,'(111)' if p==45 else '','k^',(0,5))
for p in (45,135): mark(90,p,'(110)' if p==45 else '','ko',(9,4))
for p in (0,90,180,270): mark(45,p,'(101)' if p==0 else '','ko',(0,7))
cb=fig.colorbar(m,cax=fig.add_axes([0.83,0.15,0.035,0.7])); cb.set_label(r'$10^3\,\kappa(\hat{\mathbf{n}})$')
fig.savefig('/mnt/project-files/paper/light/figs/fig4_biref.pdf'); print('ok')
