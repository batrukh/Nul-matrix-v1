import numpy as np, re, sys, matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'axes.linewidth':0.6,'font.family':'serif','mathtext.fontset':'cm',
  'xtick.major.width':0.6,'ytick.major.width':0.6,'legend.frameon':False,'pdf.fonttype':42})
B,O,A='#257de0','#f47230','#00b894'; G='#666666'
OUT='/mnt/project-files/paper/light/figs/'
W1=3.4  # one REVTeX column, inches
S='/mnt/project-files/model/s52/'
# ---------- Fig 1: Kuhn cell
from mpl_toolkits.mplot3d import Axes3D  # noqa
fig=plt.figure(figsize=(W1,2.6)); ax=fig.add_subplot(111,projection='3d')
V=np.array([[i,j,k] for i in (0,1) for j in (0,1) for k in (0,1)],float)
edges=[(a,b) for a in V for b in V if np.sum(np.abs(a-b))==1 and tuple(a)<tuple(b)]
for a,b in edges: ax.plot(*zip(a,b),color=G,lw=0.8)
# face diagonals parallel to (110),(101),(011) on every face
for a in V:
    for d in ([1,1,0],[1,0,1],[0,1,1]):
        b=a+np.array(d)
        if b.max()<=1: ax.plot(*zip(a,b),color=G,lw=0.6,ls=(0,(3,2)))
ax.plot(*zip([0,0,0],[1,1,1]),color='k',lw=1.2)
# one tetrahedron and one of its three four-link loops
T=np.array([[0,0,0],[1,0,0],[1,1,0],[1,1,1]],float)
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
faces=[[T[i] for i in f] for f in ((0,1,2),(0,1,3),(0,2,3),(1,2,3))]
ax.add_collection3d(Poly3DCollection(faces,facecolor=B,alpha=0.18,edgecolor='none'))
loop=T[[0,2,1,3,0]]
ax.plot(*loop.T,color=O,lw=2.0)
ax.text(-0.12,-0.08,-0.1,'$x$',fontsize=8); ax.text(1.04,1.04,1.06,'$x+(1,1,1)$',fontsize=7)
ax.text(1.05,-0.05,-0.12,'$\\mathbf{e}_1$',fontsize=8); ax.text(-0.05,1.05,-0.12,'$\\mathbf{e}_2$',fontsize=8); ax.text(-0.1,-0.05,1.06,'$\\mathbf{e}_3$',fontsize=8)
ax.set_axis_off(); ax.view_init(elev=18,azim=-62); ax.set_box_aspect((1,1,1))
plt.subplots_adjust(0,0,1,1); fig.savefig(OUT+'fig1_kuhn.pdf'); plt.close(fig)
# ---------- Fig 2: plaquette vs beta
rows=[l.split() for l in open(S+'q3/ana499_out.txt') if re.match(r'^\d',l)]
fig,ax=plt.subplots(figsize=(W1,2.3))
for L,c,m in ((4,B,'o'),(6,O,'s'),(8,A,'D')):
    for st,fill in (('cold',True),('hot',False)):
        d=[(float(r[1]),float(r[4].split('±')[0]),float(r[4].split('±')[1])) for r in rows if r[0]==str(L) and r[2]==st]
        d=np.array(sorted(d))
        ax.errorbar(d[:,0],d[:,1],yerr=d[:,2],fmt=m,ms=3.5 if L!=8 else 3,mfc=c if fill else 'white',mec=c,ecolor=c,elinewidth=0.6,
                    lw=0.7,color=c,ls='-' if fill else ':',label=f'$L={L}$, {st}')
ax.axvspan(0.494,0.500,color='#e0e0e0',zorder=0); ax.text(0.62,0.45,r'grey band: $\beta_c=0.497(3)$',fontsize=7,color='k')
ax.set_xlabel(r'$\beta=1/g^2$'); ax.set_ylabel(r'$\langle\cos\theta_p\rangle$'); ax.set_xlim(0.18,1.22); ax.set_ylim(0.05,0.92)
ax.legend(ncol=2,fontsize=6.5,loc='lower right',handlelength=2.2)
fig.tight_layout(pad=0.3); fig.savefig(OUT+'fig2_transition.pdf'); plt.close(fig)
# ---------- Fig 3: photon
sys.path.insert(0,S+'r506'); from disp506 import modes
pat=re.compile(r'L(\d+) b([\d.]+) k(\d): .*pooled E1 ([\d.]+)±([\d.]+)')
E=[tuple(map(float,pat.search(l).groups())) for l in open(S+'r507/e1_507_out.txt') if pat.search(l)]
E=np.array(E)
fig,(a1,a2)=plt.subplots(1,2,figsize=(2*W1*0.98,2.3))
pp=np.linspace(0.001,np.pi,200); free=np.array([modes('kuhn',[0,0,p])[1] for p in pp])
a1.plot(pp,free,color=G,lw=1.0,label='free photon (Gaussian)')
for b,c,m in ((1.0,B,'o'),(0.6,O,'s')):
    d=E[E[:,1]==b]; p=2*np.pi*d[:,2]/d[:,0]
    a1.errorbar(p,d[:,3],yerr=d[:,4],fmt=m,ms=3.5,color=c,mfc=c if b==1.0 else 'white',elinewidth=0.7,ls='none',label=fr'Monte Carlo, $\beta={b}$')
a1.set_xlabel(r'lattice momentum $p$ along a cube axis'); a1.set_ylabel(r'$E_1$ (lattice units)')
a1.set_xlim(0,1.6); a1.set_ylim(0,1.6); a1.legend(fontsize=6.5,loc='upper left'); a1.text(0.02,0.04,'(a)',transform=a1.transAxes)
rr=[l.split() for l in open(S+'q3c/result558.txt') if re.match(r'^\d\.\d\d ',l)]
bb=np.array([float(r[0]) for r in rr])
for j,(c,m,lab) in enumerate(((B,'o',r'$p=2\pi/L$'),(O,'s',r'$p=4\pi/L$'))):
    v=np.array([list(map(float,r[2+j].split('±'))) for r in rr])
    a2.errorbar(bb+(j-0.5)*0.006,v[:,0],yerr=v[:,1],fmt=m,ms=3.5,color=c,elinewidth=0.7,lw=0.7,ls='-',label=lab)
a2.axhline(1,color=G,lw=0.6); a2.axvspan(0.494,0.500,color='#e0e0e0',zorder=0)
a2.set_xlabel(r'$\beta$'); a2.set_ylabel(r'$E_1/E_1^{\rm free}$'); a2.set_xlim(0.48,1.03)
a2.legend(fontsize=6.5,loc='upper right'); a2.text(0.93,0.04,'(b)',transform=a2.transAxes)
fig.tight_layout(pad=0.3,w_pad=1.2); fig.savefig(OUT+'fig3_photon.pdf'); plt.close(fig)
# ---------- Fig 5: monopoles and the wound
rows=[l.split() for l in open(S+'q5/ana510_out.txt') if re.match(r'^(8|12) ',l)]
fig,(a1,a2)=plt.subplots(1,2,figsize=(2*W1*0.98,2.3))
for L,c,m in (('8',B,'o'),('12',O,'s')):
    d=np.array([(float(r[1]),float(r[6].split('±')[0])) for r in rows if r[0]==L and r[2]=='cold'])
    a1.semilogy(d[:,0],d[:,1],m,ms=3.5,color=c,ls='none',label=fr'$L={L}$, Coulomb (cold start)')
    h=np.array([(float(r[1]),float(r[6].split('±')[0])) for r in rows if r[0]==L and r[2]=='hot'])
    if len(h): a1.semilogy(h[:,0],h[:,1],m,ms=3.5,mfc='white',mec=c,ls='none',label=fr'$L={L}$, confined (hot start)')
x=np.linspace(0.52,1.01,50); a1.semilogy(x,np.exp(3.67-16.24*x),color=G,lw=0.7,label=r'$\ln\rho_J=3.67-16.2\,\beta$')
a1.axvspan(0.494,0.500,color='#e0e0e0',zorder=0)
a1.set_xlabel(r'$\beta$'); a1.set_ylabel(r'monopole current density $\rho_J$'); a1.legend(fontsize=6,loc='lower left'); a1.text(0.93,0.92,'(a)',transform=a1.transAxes)
wr=[l.split() for l in open(S+'q5/ana510b_out.txt') if re.match(r'^\d\.5 +cold',l)]
R=np.array([float(r[0]) for r in wr]); rin=np.array([float(r[8]) for r in wr]); rsh=np.array([float(r[10]) for r in wr]); rout=np.array([float(r[12]) for r in wr])
ok=rin>0
a2.semilogy(R[ok],rin[ok],'o-',ms=4,color=B,lw=0.8,label='inside the ball')
a2.semilogy(R,rsh,'s-',ms=4,color=O,lw=0.8,label='boundary shell')
a2.semilogy(R,rout,'D-',ms=3.5,color=A,lw=0.8,label='outside')
a2.axhline(2.342e-1,color=G,ls='--',lw=0.6); a2.text(1.4,0.30,r'bulk, $\beta=0.40$ (confined)',fontsize=6)
a2.axhline(8.78e-5,color=G,ls='--',lw=0.6); a2.text(1.4,1.15e-4,r'bulk, $\beta=0.70$ (Coulomb)',fontsize=6)
a2.set_xlabel(r'ball radius $R$'); a2.set_ylabel(r'monopole density per tetrahedron'); a2.set_xlim(1.2,4.8); a2.set_ylim(3e-5,1.5)
a2.legend(fontsize=6,loc='center right'); a2.text(0.93,0.62,'(b)',transform=a2.transAxes)
fig.tight_layout(pad=0.3,w_pad=1.2); fig.savefig(OUT+'fig5_wound.pdf'); plt.close(fig)
print('ok')
