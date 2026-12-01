"""Compact standalone network/kernel illustration using verified toy kernels."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

OUT=Path(__file__).resolve().parent
source=json.loads((OUT/'kernel-values.json').read_text())
x=np.array(source['input'])
cases=[]
for original in source['cases']:
    mask=np.array(original['mask'],bool)
    U=np.array(original['U'])
    V=np.array(original['V'])
    V[0]*=2  # Same stronger A1 inputs in every connectivity condition.
    h=U@x
    J_U=np.einsum('ij,k->ijk',V,x).reshape(3,-1)
    J_V=np.zeros((3,int(mask.sum())))
    for n,(i,j) in enumerate(zip(*np.where(mask))):J_V[i,n]=h[j]
    J=np.concatenate([J_U,J_V],axis=1)
    phi=J@J.T
    np.testing.assert_allclose(phi,np.diag(mask@(h*h))+(x@x)*(V@V.T))
    theta=np.r_[U.ravel(),V[mask]]
    def activity(t):
        v=np.zeros((3,3));v[mask]=t[6:]
        return v@t[:6].reshape(3,2)@x
    numerical=np.column_stack([(activity(theta+np.eye(len(theta))[k]*1e-6)-activity(theta-np.eye(len(theta))[k]*1e-6))/2e-6 for k in range(len(theta))])
    np.testing.assert_allclose(J,numerical,atol=1e-9)
    cases.append({'mask':mask.astype(int).tolist(),'U':U.tolist(),'V':V.tolist(),'Phi':phi.tolist()})
(OUT/'kernel-values-heterogeneous.json').write_text(json.dumps({'input':x.tolist(),'cases':cases},indent=2)+'\n')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
navy='#011F5B'
fig=plt.figure(figsize=(6.6,4.35),facecolor='white')
gs=fig.add_gridspec(3,2,left=.015,right=.86,bottom=.075,top=.92,
                    width_ratios=[2.4,1],hspace=.24,wspace=.10)
positions=[[(0,.55),(0,-.55)],[(1.3,.85),(1.3,0),(1.3,-.85)],
           [(2.6,.85),(2.6,0),(2.6,-.85)]]
for row,case in enumerate(cases):
    mask=np.array(case['mask'],dtype=bool)
    ax=fig.add_subplot(gs[row,0]);ax.set_xlim(-.18,2.78);ax.set_ylim(-1.08,1.08);ax.axis('off')
    for a in positions[0]:
        for b in positions[1]:
            ax.plot([a[0],b[0]],[a[1],b[1]],color='#94a3b8',lw=1.8*.25,zorder=1)
    for i,j in zip(*np.where(mask)):
        a,b=positions[1][j],positions[2][i]
        ax.plot([a[0],b[0]],[a[1],b[1]],color=navy,lw=1.8*abs(case['V'][i][j]),zorder=1)
    for layer_index,layer in enumerate(positions):
        points=np.array(layer)
        ax.scatter(points[:,0],points[:,1],s=220,facecolor='white',edgecolor=navy,linewidth=1.35,zorder=3)
        for j,(px,py) in enumerate(layer):
            ax.text(px,py,f'${["x","h","A"][layer_index]}_{j+1}$',ha='center',va='center',fontsize=9,color=navy,zorder=4)
    if row==0:
        for px,label in [(0,'Input'),(1.3,'Hidden'),(2.6,'Observed')]:
            ax.text(px,1.25,label,ha='center',va='bottom',fontsize=10,color=navy,clip_on=False)
    axh=fig.add_subplot(gs[row,1])
    axh.imshow(case['Phi'],vmin=0,vmax=4.5,cmap='Blues',interpolation='nearest')
    axh.set_xticks(range(3),[r'$A_1$',r'$A_2$',r'$A_3$'])
    axh.set_yticks(range(3),[r'$A_1$',r'$A_2$',r'$A_3$'])
    axh.tick_params(length=0,labelsize=8,pad=2)
    if row==0:axh.set_title(r'Activity kernel $\Phi$',fontsize=10,color=navy,pad=10)
    for spine in axh.spines.values():spine.set_visible(False)
cax=fig.add_axes([.91,.20,.022,.60])
cb=fig.colorbar(ScalarMappable(norm=Normalize(0,4.5),cmap='Blues'),cax=cax,ticks=[0,1,2,3,4])
cb.ax.tick_params(length=2,pad=3,labelsize=10)
cb.outline.set_linewidth(.5)
fig.text(.03,.012,r'Line width $\propto$ |weight|',fontsize=8,color=navy)
fig.savefig(OUT/'sparsity-kernel-compact.pdf')
fig.savefig(OUT/'sparsity-kernel-compact.png',dpi=220)
print('Saved compact standalone PDF and PNG; poster unchanged.')
