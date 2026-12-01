"""Width-48 temporal view of the saved per-layer diagnostics."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
OUT=Path(__file__).resolve().parent
records=json.loads((OUT/'diagnostics.json').read_text())['records']
rows=[r for r in records if r['width']==48 and r['raw_alignment'] is not None and r['diagonality'] is not None]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(7.2,4.8))
norm=Normalize(0,3000);cmap=LinearSegmentedColormap.from_list('PosterBlues',plt.get_cmap('Blues')(np.linspace(.3,1,256)));markers={1:'o',2:'s',3:'^'}
for layer in [1,2,3]:
 data=sorted([r for r in rows if r['layer']==layer],key=lambda r:r['step'])
 ax.scatter([r['diagonality'] for r in data],[r['raw_alignment'] for r in data],c=[r['step'] for r in data],cmap=cmap,norm=norm,marker=markers[layer],s=34,alpha=.45,edgecolors='white',linewidths=.25)
ax.set(xlim=(.60,1.015),ylim=(min(.72, np.floor(min(r['raw_alignment'] for r in rows)*20)/20-.01),1.015),xlabel=r'Diagonal fraction: $\sum_i\Phi_{ii}^2\,/\,\sum_{i,k}\Phi_{ik}^2$',ylabel='Alignment with unscaled negative gradient (r)')
ax.set_title('Width 48: kernel diagonality and alignment',loc='left',fontsize=13,fontweight='bold',pad=14)
ax.legend(handles=[Line2D([],[],color='#64748b',marker=markers[l],ls='',label=f'Layer {l}') for l in [1,2,3]],loc='lower right',frameon=False,fontsize=10)
cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=ax,pad=.035,fraction=.045)
cb.set_label('SGD step');cb.set_ticks([0,1000,2000,3000]);cb.outline.set_visible(False)
fig.text(.12,.015,'One point per layer and checkpoint; correlations across active neurons.',fontsize=9,color='#475569')
fig.subplots_adjust(left=.12,right=.86,bottom=.18,top=.87)
fig.savefig(OUT/'diagonality-alignment-time.png',dpi=200)
fig.savefig(OUT/'diagonality-alignment-time.pdf')
for layer in [1,2,3]:
 for label,predicate in [('early',lambda t:t<750),('late',lambda t:t>=2250)]:
  d=[r for r in rows if r['layer']==layer and predicate(r['step'])]
  print(layer,label,'median D,r:',np.median([r['diagonality'] for r in d]),np.median([r['raw_alignment'] for r in d]))
