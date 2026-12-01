from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
summary=[]
for kind in ['width','depth']:
 for path in sorted(OUT.glob(f'{kind}_*_seed_*.json')):
  d=json.loads(path.read_text());v=d['config'][kind]
  for l in range(1,d['config']['depth']+1):
   rows=[r for r in d['records'] if r['layer']==l]
   for method in ['raw','scaled']:
    vals=[r[method] for r in rows if r[method] is not None]
    summary.append(dict(sweep=kind,value=v,layer=l,method=method,seed=d['config']['network_seed'],valid=len(vals),total=len(rows),median=float(np.median(vals)) if vals else None))
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
colors={'raw':'#d97706','scaled':'#2563eb'}
def panel(ax,kind,layer):
 for method in ['raw','scaled']:
  rows=[r for r in summary if r['sweep']==kind and r['layer']==layer and r['method']==method]
  xs=sorted(set(r['value'] for r in rows));means=[];sds=[]
  for x in xs:
   vals=[r['median'] for r in rows if r['value']==x and r['median'] is not None]
   means.append(np.mean(vals) if vals else np.nan);sds.append(np.std(vals,ddof=1) if len(vals)>1 else np.nan)
  means=np.array(means);sds=np.array(sds)
  ax.fill_between(xs,means-sds,means+sds,color=colors[method],alpha=.13,lw=0)
  if len(xs)==1: ax.errorbar(xs,means,yerr=sds,fmt='none',ecolor=colors[method],capsize=4,lw=1.2)
  ax.plot(xs,means,color=colors[method],ls='--' if method=='scaled' else '-',marker='s' if method=='scaled' else 'o',ms=3.5,lw=1.6)
 ax.set_title(f'Hidden layer {layer}',fontweight='bold',fontsize=11)
 ax.set_ylim(-.05,1.05);ax.set_yticks([0,.5,1])
 if kind=='width':
  ax.set_xscale('log',base=2);ax.set_xticks([4,16,64,256,512],labels=['4','16','64','256','512']);ax.tick_params(axis='x',labelsize=9)
  ax.set_xlabel('Hidden layer width')
 else:
  ax.set_xlim(1.7,8.3);ax.set_xticks(range(2,9));ax.set_xlabel('Total hidden layers')
handles=[Line2D([],[],color=colors['scaled'],ls='--',marker='s',ms=4,label='Gradient scaled by diagonal gains'),Line2D([],[],color=colors['raw'],marker='o',ms=4,label='Unscaled negative gradient')]
fig,axes=plt.subplots(1,3,figsize=(10.6,3.8),sharey=True)
for layer,ax in enumerate(axes,1):panel(ax,'width',layer)
axes[0].set_ylabel('Within-layer Pearson r')
fig.suptitle('Width sweep: alignment within each layer (depth = 3)',fontsize=14,fontweight='bold',y=.99)
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False,fontsize=10)
fig.subplots_adjust(left=.065,right=.99,top=.73,bottom=.23,wspace=.13)
fig.text(.065,.035,'Mean ± 1 SD across runs; ≥3 active neurons per checkpoint. Width 4: 8 / 8 / 4 valid runs by layer; other widths: 10.',fontsize=9,color='#475569')
for ext in ['pdf','png']:fig.savefig(OUT/f'width-by-layer.{ext}',dpi=200)
plt.close(fig)
fig,axes=plt.subplots(2,4,figsize=(11,6),sharey=True)
for layer,ax in enumerate(axes.flat,1):panel(ax,'depth',layer)
for ax in axes[:,0]:ax.set_ylabel('Within-layer Pearson r')
fig.suptitle('Depth sweep: alignment within each layer (width = 32)',fontsize=14,fontweight='bold',y=.99)
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.95),ncol=2,frameon=False,fontsize=10)
fig.subplots_adjust(left=.065,right=.99,top=.82,bottom=.14,wspace=.17,hspace=.62)
fig.text(.065,.025,'Mean ± 1 SD of training-median r across 10 runs. Each layer is shown only in networks containing that layer.',fontsize=9,color='#475569')
for ext in ['pdf','png']:fig.savefig(OUT/f'depth-by-layer.{ext}',dpi=200)
plt.close(fig)
for kind in ['width','depth']:
 print(kind)
 for v in sorted(set(r['value'] for r in summary if r['sweep']==kind)):
  print(v,[(l,round(np.nanmean([r['median'] if r['median'] is not None else np.nan for r in summary if r['sweep']==kind and r['value']==v and r['layer']==l and r['method']=='scaled']),3),min(r['valid'] for r in summary if r['sweep']==kind and r['value']==v and r['layer']==l)) for l in range(1,(3 if kind=='width' else v)+1)])
