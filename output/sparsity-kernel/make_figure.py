"""Standalone exact linear-network example; not included in the poster."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

OUT = Path(__file__).resolve().parent
NAVY, GRAY, RED = '#011F5B', '#94a3b8', '#990000'
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
                     'pdf.fonttype':42, 'axes.spines.top':False,
                     'axes.spines.right':False})
x = np.ones(2)/np.sqrt(2)
U = np.full((3,2), .25)
h = U @ x
masks = [np.ones((3,3),bool),
         np.array([[1,1,0],[0,1,1],[1,0,1]],bool), np.eye(3,dtype=bool)]
titles = ['Dense: every output shares upstream weights',
          'Fewer shared paths: partial overlap',
          'Disjoint hidden inputs: no shared upstream weights']
fig = plt.figure(figsize=(12,10.5), facecolor='white')
fig.text(.055,.964,'Shared upstream weights couple activity changes',
         fontsize=21,weight='bold',color=NAVY)
fig.text(.055,.932,'Same eight neurons and input; two trainable weight layers. Progressively fewer hidden-to-output connections.',
         fontsize=11,color='#475569')
gs = fig.add_gridspec(3,3,left=.055,right=.945,top=.87,bottom=.16,
                      width_ratios=[2.4,1,1.2],hspace=.50,wspace=.28)
records=[]
for row,(mask,title) in enumerate(zip(masks,titles)):
    degree=mask.sum(axis=1)
    V=mask/np.sqrt(degree[:,None])
    # Parameters are all six U entries and only existing V entries.
    J_U=np.einsum('ij,k->ijk',V,x).reshape(3,-1)
    J_V=np.zeros((3,int(mask.sum())))
    for n,(i,j) in enumerate(zip(*np.where(mask))): J_V[i,n]=h[j]
    J=np.concatenate([J_U,J_V],axis=1)
    phi=J@J.T
    expected=np.diag(mask@(h*h))+(x@x)*(V@V.T)
    np.testing.assert_allclose(phi,expected)
    # Independently verify the derivatives with central finite differences.
    pairs=list(zip(*np.where(mask)))
    theta=np.r_[U.ravel(),V[mask]]
    def activity(t):
        v=np.zeros((3,3));v[mask]=t[6:]
        return v@t[:6].reshape(3,2)@x
    numerical=np.column_stack([(activity(theta+np.eye(len(theta))[k]*1e-6)-
                               activity(theta-np.eye(len(theta))[k]*1e-6))/2e-6
                              for k in range(len(theta))])
    np.testing.assert_allclose(J,numerical,atol=1e-9)
    normalized=phi/np.sqrt(np.outer(np.diag(phi),np.diag(phi)))
    ax=fig.add_subplot(gs[row,0]);ax.set_xlim(-.4,4.55);ax.set_ylim(-1.45,1.75);ax.axis('off')
    ax.set_title(f'{chr(65+row)}  {title}',loc='left',color=NAVY,fontsize=12,weight='bold',pad=16)
    pos=[[(0,.65),(0,-.65)],[(2,1),(2,0),(2,-1)],[(4,1),(4,0),(4,-1)]]
    for a in pos[0]:
        for b in pos[1]:ax.plot([a[0],b[0]],[a[1],b[1]],color=GRAY,lw=1.4,zorder=1)
    for i,j in zip(*np.where(mask)):
        a,b=pos[1][j],pos[2][i]
        ax.plot([a[0],b[0]],[a[1],b[1]],color=NAVY,lw=1.8,alpha=.8,zorder=1)
    for layer,positions in enumerate(pos):
        for j,(px,py) in enumerate(positions):
            ax.add_patch(Circle((px,py),.19,facecolor='white',edgecolor=NAVY,lw=1.7,zorder=3))
            ax.text(px,py, f'{["x","h","A"][layer]}{j+1}',ha='center',va='center',fontsize=10,color=NAVY,zorder=4)
    for px,label in [(0,'Input'),(2,'Hidden'),(4,'Observed')]:
        ax.text(px,-1.39,label,ha='center',fontsize=10,color='#475569')
    axh=fig.add_subplot(gs[row,1])
    im=axh.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
    axh.set_xticks(range(3),['A1','A2','A3']);axh.set_yticks(range(3),['A1','A2','A3'])
    axh.tick_params(length=0,labelsize=10)
    axh.set_title('Normalized kernel',fontsize=11,color=NAVY,pad=10)
    for i in range(3):
        for j in range(3):axh.text(j,i,f'{normalized[i,j]:.2f}',ha='center',va='center',fontsize=11,
                                  color='white' if normalized[i,j]>.55 else NAVY)
    for sp in axh.spines.values():sp.set_visible(False)
    axt=fig.add_subplot(gs[row,2]);axt.axis('off')
    shared=int(np.sum(mask[0]&mask[1]))
    axt.text(0,.77,f'{int(mask.sum())} hidden-to-output edges',fontsize=12,weight='bold',color=NAVY)
    axt.text(0,.58,f'{shared} shared hidden '+('input' if shared==1 else 'inputs')+'\nper output pair',fontsize=11,linespacing=1.5)
    axt.text(0,.27,f'Off-diagonal coupling: {normalized[0,1]:.2f}',fontsize=11,color=NAVY,weight='bold')
    records.append({'mask':mask.astype(int).tolist(),'U':U.tolist(),'V':V.tolist(),
                    'Phi':phi.tolist(),'normalized_Phi':normalized.tolist()})
fig.text(.055,.105,r'$\Phi_{ik}=\delta_{ik}\sum_{j:\,j\to i}h_j^2+\|x\|^2\sum_j V_{ij}V_{kj}$',fontsize=17,color=NAVY)
fig.text(.055,.066,r'Heatmaps: $\Phi_{ik}/\sqrt{\Phi_{ii}\Phi_{kk}}$; identical 0–1 scale. Linear units, no biases; all existing weights trainable.',fontsize=10)
fig.text(.055,.039,'Illustrative construction: positive weights, identical hidden-weight values across cases, unit-norm output rows. Sparsity alone does not guarantee diagonality.',fontsize=10,color='#475569')
fig.savefig(OUT/'sparsity-kernel-draft.pdf')
fig.savefig(OUT/'sparsity-kernel-draft.png',dpi=170)
(OUT/'kernel-values.json').write_text(json.dumps({'input':x.tolist(),'cases':records},indent=2)+'\n')
print('Saved standalone PNG, PDF, and kernel values. Analytic and finite-difference checks passed.')
